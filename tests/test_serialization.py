"""Unit tests for single-file binary serialization (.pt and .safetensors), latest checkpoint discovery, and Model Card generation."""

import time
from datetime import datetime
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForTokenClassification

from nssp.data.dataset import DatasetStats
from nssp.modeling.model_card import generate_model_card
from nssp.modeling.serialization import (
    build_model_run_dir,
    find_latest_binary,
    load_binary,
    load_pretrained_cache_first,
    resolve_weights_filename,
    save_binary,
)


@pytest.fixture()
def tiny_bert_model():
    """Create a tiny BERT token classification model for fast serialization tests."""
    config = AutoConfig.from_pretrained(
        "bert-base-cased",
        num_labels=2,
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
    )
    return AutoModelForTokenClassification.from_config(config)


@pytest.mark.parametrize("ext", [".pt", ".safetensors"])
def test_single_file_binary_roundtrip(tmp_path: Path, tiny_bert_model, ext: str) -> None:
    """Saving a model must produce ONLY ONE binary file and round-trip weights + metadata (including max_length)."""
    binary_path = tmp_path / f"splitter_model{ext}"

    save_binary(
        model=tiny_bert_model,
        path=binary_path,
        backbone="bert-base-cased",
        threshold=0.72,
        max_length=256,
        extra_metadata={"test_run": "true"},
        include_architecture_config=True,
    )

    files_in_dir = list(tmp_path.iterdir())
    assert files_in_dir == [binary_path]

    loaded_model, metadata = load_binary(binary_path, device="cpu")
    assert metadata["backbone"] == "bert-base-cased"
    assert pytest.approx(float(metadata["threshold"]), rel=1e-5) == 0.72
    assert int(metadata["max_length"]) == 256

    for (k1, v1), (k2, v2) in zip(
        tiny_bert_model.state_dict().items(),
        loaded_model.state_dict().items(),
        strict=True,
    ):
        assert k1 == k2
        assert torch.allclose(v1, v2, atol=1e-6)


def test_find_latest_binary_selects_most_recent_file(tmp_path: Path, tiny_bert_model) -> None:
    """find_latest_binary must find the newest weights.<ext> across versioned run subfolders."""
    run_1 = build_model_run_dir(
        tmp_path, "bert-base-cased", timestamp=datetime(2026, 11, 27, 17, 10)
    )
    first_path = run_1 / resolve_weights_filename("pt")
    save_binary(
        tiny_bert_model,
        first_path,
        backbone="bert-base-cased",
        threshold=0.5,
        include_architecture_config=True,
    )

    time.sleep(0.05)

    run_2 = build_model_run_dir(
        tmp_path, "answerdotai/ModernBERT-base", timestamp=datetime(2026, 11, 27, 17, 20)
    )
    second_path = run_2 / resolve_weights_filename("safetensors")
    save_binary(
        tiny_bert_model,
        second_path,
        backbone="bert-base-cased",
        threshold=0.5,
        include_architecture_config=True,
    )

    assert run_1.name == "2026-11-27-17-10_bert-base-cased"
    assert run_2.name == "2026-11-27-17-20_answerdotai__ModernBERT-base"
    assert find_latest_binary(tmp_path) == second_path

    # load_binary must also accept the run directory directly
    _, meta = load_binary(run_2, device="cpu")
    assert meta["backbone"] == "bert-base-cased"


def test_generate_model_card_writes_comprehensive_markdown(tmp_path: Path) -> None:
    """Model card generator must write a Markdown file with performance, dataset stats, and binary details."""
    card_path = tmp_path / "MODEL_CARD.md"
    binary_path = tmp_path / "model.safetensors"
    binary_path.write_bytes(b"0" * 1024)

    train_stats = DatasetStats(
        split_name="train",
        num_files=1,
        num_blocks=2400,
        num_sentences=12500,
        num_filtered_short_sentences=300,
        total_valid_tokens=310000,
        num_label_zero=297500,
        num_label_one=12500,
    )

    content = generate_model_card(
        output_path=card_path,
        backbone="bert-base-cased",
        binary_path=binary_path,
        train_stats=train_stats,
        val_stats=None,
        metrics={
            "precision_boundary": 0.965,
            "recall_boundary": 0.958,
            "f1_boundary": 0.961,
            "exact_sentence_f1": 0.934,
        },
        training_args_summary={"epochs": 3, "learning_rate": 3e-5, "class_weights": [1.0, 4.74]},
    )

    assert card_path.exists()
    assert "bert-base-cased" in content
    assert "12,500" in content or "12500" in content
    assert "0.961" in content
    assert "0.934" in content


def test_load_pretrained_cache_first_hit_fallback_and_error() -> None:
    """Cache-first loader must use local cache first, fall back to remote on miss, and raise clear error if both fail."""
    calls: list[bool] = []

    class CacheHitLoader:
        @classmethod
        def from_pretrained(cls, backbone: str, local_files_only: bool = False, **kwargs):
            calls.append(local_files_only)
            return f"loaded:{backbone}"

    assert (
        load_pretrained_cache_first(CacheHitLoader, "bert-base-cased") == "loaded:bert-base-cased"
    )
    assert calls == [True]

    calls.clear()

    class CacheMissThenRemoteLoader:
        @classmethod
        def from_pretrained(cls, backbone: str, local_files_only: bool = False, **kwargs):
            calls.append(local_files_only)
            if local_files_only:
                raise OSError("not in local cache")
            return f"downloaded:{backbone}"

    assert (
        load_pretrained_cache_first(CacheMissThenRemoteLoader, "bert-base-cased")
        == "downloaded:bert-base-cased"
    )
    assert calls == [True, False]

    class AlwaysFailsLoader:
        @classmethod
        def from_pretrained(cls, backbone: str, local_files_only: bool = False, **kwargs):
            raise OSError("network offline")

    with pytest.raises(RuntimeError, match="internet connection"):
        load_pretrained_cache_first(AlwaysFailsLoader, "missing/model-xyz")
