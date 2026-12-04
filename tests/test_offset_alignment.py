"""Unit tests for character-to-token offset_mapping alignment."""

import pytest
from transformers import AutoTokenizer

from nssp.data.dataset import SentenceBoundaryDataset, build_packed_sample


@pytest.fixture(scope="module")
def bert_tokenizer():
    """Load the default cased Fast Tokenizer ('bert-base-cased')."""
    return AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)


def test_offset_mapping_exact_reconstruction_and_length_invariant(bert_tokenizer) -> None:
    """Verify len(labels) == len(input_ids) and that slicing at label==1 reconstructs exact sentences."""
    sentences = [
        "Dr. Smith arrived from the U.S.A. at 9:30 a.m. yesterday.",
        "Former Pastor, Deputy Implicated In Church Child Sex Abuse",
        'Wait... did he really say "yes."?',
    ]
    sample = build_packed_sample(sentences, bert_tokenizer, max_length=512)

    input_ids = sample["input_ids"]
    attention_mask = sample["attention_mask"]
    labels = sample["labels"]
    offsets = sample["offset_mapping"]
    joined_text = sample["text"]

    # Invariant 1: Exact sequence length alignment
    assert len(input_ids) == len(labels) == len(attention_mask) == len(offsets)

    # Invariant 2: Special tokens [CLS] and [SEP] have label -100
    assert labels[0] == -100
    assert labels[-1] == -100

    # Invariant 3: Exactly one '1' per sentence in the block (only final subword gets 1)
    positive_indices = [idx for idx, lbl in enumerate(labels) if lbl == 1]
    assert len(positive_indices) == len(sentences)

    # Invariant 4: Slicing the raw string at offset_mapping[idx][1] reproduces the exact input sentences
    reconstructed = []
    prev_end = 0
    for idx in positive_indices:
        end_char = offsets[idx][1]
        reconstructed.append(joined_text[prev_end:end_char].strip())
        prev_end = end_char

    assert reconstructed == sentences

    dataset = SentenceBoundaryDataset([sample])
    assert len(dataset) == 1
    assert set(dataset[0].keys()) == {"input_ids", "attention_mask", "labels"}
