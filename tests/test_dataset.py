"""Unit tests for SentenceDataModule (single file 80/20, directory with/without val files, word filtering)."""

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from nssp.data.dataset import SentenceDataModule


@pytest.fixture(scope="module")
def bert_tokenizer():
    """Load the default cased Fast Tokenizer ('bert-base-cased')."""
    return AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)


def _write_jsonl(path: Path, blocks: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for sents in blocks:
            f.write(json.dumps({"sentences": sents}) + "\n")


def test_single_jsonl_file_uses_80_20_split(tmp_path: Path, bert_tokenizer) -> None:
    """Passing a single .jsonl file must split its blocks 80/20 into train and validation."""
    blocks = [
        [
            f"This is sample sentence number {i} for testing.",
            f"Another valid sentence {i} follows here.",
        ]
        for i in range(10)
    ]
    data_file = tmp_path / "custom.jsonl"
    _write_jsonl(data_file, blocks)

    dm = SentenceDataModule(
        data_path=data_file, tokenizer=bert_tokenizer, min_sentence_words=4, seed=42
    )
    train_ds, val_ds = dm.prepare()

    assert len(train_ds) == 8
    assert len(val_ds) == 2
    assert train_ds.stats.num_files == 1
    assert val_ds.stats.num_files == 1


def test_directory_with_val_or_validation_jsonl_uses_explicit_split(
    tmp_path: Path, bert_tokenizer
) -> None:
    """A directory with val.jsonl / validation.jsonl must use matching files as val and the rest as train."""
    _write_jsonl(
        tmp_path / "train_a.jsonl",
        [["First training sentence from file A.", "Second training sentence from file A."]],
    )
    _write_jsonl(
        tmp_path / "train_b.jsonl",
        [["First training sentence from file B.", "Second training sentence from file B."]],
    )
    _write_jsonl(tmp_path / "val.jsonl", [["First validation sentence from val file."]])
    _write_jsonl(
        tmp_path / "extra_validation.jsonl", [["Second validation sentence from validation file."]]
    )

    dm = SentenceDataModule(data_path=tmp_path, tokenizer=bert_tokenizer, min_sentence_words=4)
    train_ds, val_ds = dm.prepare()

    assert len(train_ds) == 2
    assert len(val_ds) == 2
    assert train_ds.stats.num_files == 2
    assert val_ds.stats.num_files == 2
    assert all("training" in s["text"] for s in train_ds.samples)
    assert all("validation" in s["text"] for s in val_ds.samples)


def test_directory_without_val_files_falls_back_to_80_20_split(
    tmp_path: Path, bert_tokenizer
) -> None:
    """A directory containing only non-val .jsonl files must pool them and split 80/20."""
    _write_jsonl(
        tmp_path / "part1.jsonl", [[f"Sentence one in part one block {i}."] for i in range(5)]
    )
    _write_jsonl(
        tmp_path / "part2.jsonl", [[f"Sentence one in part two block {i}."] for i in range(5)]
    )

    dm = SentenceDataModule(
        data_path=tmp_path, tokenizer=bert_tokenizer, min_sentence_words=4, seed=7
    )
    train_ds, val_ds = dm.prepare()

    assert len(train_ds) == 8
    assert len(val_ds) == 2
    assert train_ds.stats.num_files == 2
    assert val_ds.stats.num_files == 2


def test_min_sentence_words_filters_short_sentences_and_empty_blocks(
    tmp_path: Path, bert_tokenizer
) -> None:
    """Sentences with fewer than min_sentence_words must be filtered out; empty blocks must be skipped."""
    _write_jsonl(
        tmp_path / "train.jsonl",
        [
            ["Bush", "Good news.", "This sentence clearly has more than four words."],
            ["SD", "Ok."],  # All sentences < 4 words -> entire block skipped
        ],
    )
    _write_jsonl(
        tmp_path / "val.jsonl",
        [["This validation sentence also has enough words to stay."]],
    )

    dm = SentenceDataModule(data_path=tmp_path, tokenizer=bert_tokenizer, min_sentence_words=4)
    train_ds, val_ds = dm.prepare()

    assert len(train_ds) == 1
    assert train_ds.samples[0]["sentences"] == ["This sentence clearly has more than four words."]
    assert train_ds.stats.num_filtered_short_sentences == 4
    assert len(val_ds) == 1
