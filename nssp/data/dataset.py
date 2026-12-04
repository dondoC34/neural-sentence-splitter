"""JSONL dataset loading, train/val splitting, sentence filtering, and offset_mapping alignment."""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\b[a-zA-Z0-9]+\b")
_VAL_FILENAME_RE = re.compile(r"(?:^|[_\-])val(?:idation)?\.jsonl$", re.IGNORECASE)


@dataclass
class DatasetStats:
    """Summary statistics of a prepared dataset split (used in the Model Card)."""

    split_name: str = "train"
    num_files: int = 0
    num_blocks: int = 0
    num_sentences: int = 0
    num_filtered_short_sentences: int = 0
    total_valid_tokens: int = 0
    num_label_zero: int = 0
    num_label_one: int = 0

    @property
    def positive_ratio(self) -> float:
        """Fraction of valid content tokens that are sentence boundaries (label == 1)."""
        if self.total_valid_tokens == 0:
            return 0.0
        return self.num_label_one / self.total_valid_tokens

    def to_dict(self) -> dict[str, Any]:
        """Convert stats to a plain dictionary including computed positive_ratio."""
        d = asdict(self)
        d["positive_ratio"] = self.positive_ratio
        return d


def count_words(text: str) -> int:
    """Count alphanumeric words in a sentence string."""
    return len(_WORD_RE.findall(text))


def build_packed_sample(
    sentences: list[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
) -> dict[str, Any]:
    """Concatenate consecutive sentences and align token labels via Fast Tokenizer offset_mapping.

    Each sentence is stripped and joined with a single space `' '`. For every sentence we record
    its exact character end index `end_char`. Any content token whose `offset_mapping[t][1]` equals
    a recorded `end_char` gets label `1`; other content tokens get `0`; special tokens get `-100`.
    """
    if not tokenizer.is_fast:
        raise ValueError(
            "Tokenizer must be a HuggingFace Fast Tokenizer to support return_offsets_mapping=True."
        )

    cleaned_sentences = [s.strip() for s in sentences if s.strip()]
    if not cleaned_sentences:
        raise ValueError("Cannot build a packed sample from an empty list of sentences.")

    joined_parts: list[str] = []
    boundary_char_ends: set[int] = set()
    cursor = 0

    for idx, sent in enumerate(cleaned_sentences):
        if idx > 0:
            joined_parts.append(" ")
            cursor += 1
        joined_parts.append(sent)
        cursor += len(sent)
        boundary_char_ends.add(cursor)

    joined_text = "".join(joined_parts)

    encoded = tokenizer(
        joined_text,
        max_length=max_length,
        truncation=True,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )

    input_ids: list[int] = encoded["input_ids"]
    attention_mask: list[int] = encoded["attention_mask"]
    offset_mapping: list[tuple[int, int]] = [tuple(pair) for pair in encoded["offset_mapping"]]
    special_ids = set(tokenizer.all_special_ids)

    labels: list[int] = []
    for tok_id, (start_char, end_char) in zip(input_ids, offset_mapping, strict=True):
        if (start_char == 0 and end_char == 0) or tok_id in special_ids:
            labels.append(-100)
        elif end_char in boundary_char_ends:
            labels.append(1)
        else:
            labels.append(0)

    return {
        "text": joined_text,
        "sentences": cleaned_sentences,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "offset_mapping": offset_mapping,
    }


class SentenceBoundaryDataset(Dataset):
    """PyTorch Dataset wrapping tokenized multi-sentence boundary classification samples."""

    def __init__(self, samples: list[dict[str, Any]], stats: DatasetStats | None = None) -> None:
        """Initialize the dataset with pre-aligned sample dicts and optional statistics."""
        self.samples = samples
        self.stats = stats or DatasetStats()

    def __len__(self) -> int:
        """Return total number of packed multi-sentence examples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return tokenized tensors (`input_ids`, `attention_mask`, `labels`) for HuggingFace Trainer."""
        item = self.samples[index]
        return {
            "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(item["labels"], dtype=torch.long),
        }


class SentenceDataModule:
    """Simplified dataset loader and preparer for `.jsonl` files containing `{"sentences": [...]}` blocks.

    Path resolution rules:
    - If `data_path` is a single `.jsonl` file: loads all blocks and splits them 80/20 (controlled by `val_split`).
    - If `data_path` is a directory: finds all `*.jsonl` files and partitions them using the pattern
      `val(idation)?.jsonl` (case-insensitive, exact name or `_val.jsonl` / `-val.jsonl` suffix):
      - If at least one validation file matches: matching files form the validation set, and all
        remaining `.jsonl` files form the training set.
      - If no validation file matches: loads all `.jsonl` files together and performs an 80/20 split.
    """

    def __init__(
        self,
        data_path: str | Path,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
        min_sentence_words: int = 4,
        val_split: float = 0.2,
        seed: int = 42,
        max_train_samples: int | None = None,
        max_val_samples: int | None = None,
    ) -> None:
        if not tokenizer.is_fast:
            raise ValueError("Tokenizer must be a HuggingFace Fast Tokenizer (use_fast=True).")
        if not (0.0 < val_split < 1.0):
            raise ValueError(f"val_split must be strictly between 0 and 1, got {val_split}.")
        if min_sentence_words < 0:
            raise ValueError(f"min_sentence_words must be >= 0, got {min_sentence_words}.")

        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.min_sentence_words = min_sentence_words
        self.val_split = val_split
        self.seed = seed
        self.max_train_samples = max_train_samples
        self.max_val_samples = max_val_samples

        self.train_dataset: SentenceBoundaryDataset | None = None
        self.val_dataset: SentenceBoundaryDataset | None = None

    @staticmethod
    def is_validation_file(path: Path) -> bool:
        """Return True if the filename matches `val(idation)?.jsonl` (exact or `_val`/`-val` suffix)."""
        return bool(_VAL_FILENAME_RE.search(path.name))

    @staticmethod
    def _read_jsonl_blocks(files: list[Path]) -> list[list[str]]:
        """Read all non-empty `{"sentences": [...]}` blocks from a list of `.jsonl` files."""
        blocks: list[list[str]] = []
        for file_path in files:
            with file_path.open("r", encoding="utf-8") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if not isinstance(obj, dict) or not isinstance(obj.get("sentences"), list):
                        raise ValueError(
                            f"Invalid JSONL format at {file_path}:{line_no}: expected object with 'sentences' list."
                        )
                    sents = [str(s).strip() for s in obj["sentences"] if str(s).strip()]
                    if sents:
                        blocks.append(sents)
        return blocks

    def _resolve_files(self) -> tuple[list[Path], list[Path]]:
        """Resolve `data_path` into `(train_files, val_files)` lists."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.data_path}")

        if self.data_path.is_file():
            if self.data_path.suffix.lower() != ".jsonl":
                raise ValueError(f"Expected a .jsonl file, got: {self.data_path}")
            return [self.data_path], []

        if self.data_path.is_dir():
            jsonl_files = sorted(
                p for p in self.data_path.iterdir() if p.is_file() and p.suffix.lower() == ".jsonl"
            )
            if not jsonl_files:
                raise FileNotFoundError(f"No .jsonl files found in directory: {self.data_path}")

            val_files = [p for p in jsonl_files if self.is_validation_file(p)]
            train_files = [p for p in jsonl_files if not self.is_validation_file(p)]

            if val_files:
                if not train_files:
                    raise ValueError(
                        f"Directory '{self.data_path}' contains validation file(s) {[p.name for p in val_files]} "
                        "but no training .jsonl files."
                    )
                return train_files, val_files

            return jsonl_files, []

        raise ValueError(f"Unsupported dataset path: {self.data_path}")

    def _build_split(
        self,
        raw_blocks: list[list[str]],
        split_name: str,
        num_files: int,
        max_samples: int | None,
    ) -> SentenceBoundaryDataset:
        """Filter short sentences, guard against >max_length blocks, and tokenize into a Dataset."""
        stats = DatasetStats(split_name=split_name, num_files=num_files)
        samples: list[dict[str, Any]] = []

        for block in raw_blocks:
            if max_samples is not None and len(samples) >= max_samples:
                break

            if self.min_sentence_words > 0:
                kept: list[str] = []
                for sent in block:
                    if count_words(sent) >= self.min_sentence_words:
                        kept.append(sent)
                    else:
                        stats.num_filtered_short_sentences += 1
            else:
                kept = list(block)

            if not kept:
                continue

            # Guard against > max_length blocks (e.g., when switching tokenizers) without mid-sentence truncation
            while len(kept) > 1:
                n_toks = len(
                    self.tokenizer(" ".join(kept), truncation=False, add_special_tokens=True)[
                        "input_ids"
                    ]
                )
                if n_toks <= self.max_length:
                    break
                kept.pop()

            n_toks = len(
                self.tokenizer(" ".join(kept), truncation=False, add_special_tokens=True)[
                    "input_ids"
                ]
            )
            if n_toks > self.max_length:
                continue

            sample = build_packed_sample(kept, tokenizer=self.tokenizer, max_length=self.max_length)
            samples.append(sample)

            n_zeros = sum(1 for lbl in sample["labels"] if lbl == 0)
            n_ones = sum(1 for lbl in sample["labels"] if lbl == 1)
            stats.num_sentences += len(kept)
            stats.num_label_zero += n_zeros
            stats.num_label_one += n_ones
            stats.total_valid_tokens += n_zeros + n_ones

        stats.num_blocks = len(samples)
        return SentenceBoundaryDataset(samples=samples, stats=stats)

    def prepare(self) -> tuple[SentenceBoundaryDataset, SentenceBoundaryDataset]:
        """Load, split (if needed), filter, and tokenize into `(train_dataset, val_dataset)`."""
        train_files, val_files = self._resolve_files()

        if val_files:
            logger.info(
                "Resolved explicit split from '%s': %d train file(s) %s, %d val file(s) %s",
                self.data_path,
                len(train_files),
                [p.name for p in train_files],
                len(val_files),
                [p.name for p in val_files],
            )
            train_blocks = self._read_jsonl_blocks(train_files)
            val_blocks = self._read_jsonl_blocks(val_files)
            train_num_files = len(train_files)
            val_num_files = len(val_files)
        else:
            logger.info(
                "No explicit val(idation)?.jsonl found at '%s': applying %.0f/%.0f split across %d file(s) %s",
                self.data_path,
                (1 - self.val_split) * 100,
                self.val_split * 100,
                len(train_files),
                [p.name for p in train_files],
            )
            all_blocks = self._read_jsonl_blocks(train_files)
            if len(all_blocks) < 2:
                raise ValueError(
                    f"Need at least 2 blocks to perform an {int((1 - self.val_split) * 100)}/"
                    f"{int(self.val_split * 100)} train/val split, got {len(all_blocks)}."
                )
            rng = random.Random(self.seed)
            shuffled = list(all_blocks)
            rng.shuffle(shuffled)
            val_count = max(1, int(round(len(shuffled) * self.val_split)))
            val_count = min(val_count, len(shuffled) - 1)
            val_blocks = shuffled[:val_count]
            train_blocks = shuffled[val_count:]
            train_num_files = len(train_files)
            val_num_files = len(train_files)

        self.train_dataset = self._build_split(
            train_blocks,
            split_name="train",
            num_files=train_num_files,
            max_samples=self.max_train_samples,
        )
        self.val_dataset = self._build_split(
            val_blocks,
            split_name="validation",
            num_files=val_num_files,
            max_samples=self.max_val_samples,
        )
        logger.info(
            "Prepared train: %d blocks, %d sentences (%d short filtered, %.2f%% boundary tokens)",
            self.train_dataset.stats.num_blocks,
            self.train_dataset.stats.num_sentences,
            self.train_dataset.stats.num_filtered_short_sentences,
            self.train_dataset.stats.positive_ratio * 100,
        )
        logger.info(
            "Prepared validation: %d blocks, %d sentences (%d short filtered, %.2f%% boundary tokens)",
            self.val_dataset.stats.num_blocks,
            self.val_dataset.stats.num_sentences,
            self.val_dataset.stats.num_filtered_short_sentences,
            self.val_dataset.stats.positive_ratio * 100,
        )
        return self.train_dataset, self.val_dataset
