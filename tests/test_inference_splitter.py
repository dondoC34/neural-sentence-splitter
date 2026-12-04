"""Unit tests for the unified NeuralSentenceSplitter (multi-boundary sliding window, fallback, fit, binary load)."""

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

from nssp.config import TrainingConfig
from nssp.data.dataset import SentenceBoundaryDataset, build_packed_sample
from nssp.modeling.splitter import NeuralSentenceSplitter


class MockBoundaryModel(torch.nn.Module):
    """Deterministic mock token classification model that predicts '1' on target punctuation token IDs."""

    def __init__(self, boundary_token_ids: set[int], default_prob_one: float = 0.01) -> None:
        super().__init__()
        self.boundary_token_ids = boundary_token_ids
        self.default_prob_one = default_prob_one
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))
        self.call_count = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ):
        self.call_count += 1
        batch_size, seq_len = input_ids.shape
        logits = torch.zeros((batch_size, seq_len, 2), dtype=torch.float32)
        low_logit = float(torch.special.logit(torch.tensor(self.default_prob_one)).item())

        for b in range(batch_size):
            for t in range(seq_len):
                tok_id = int(input_ids[b, t].item())
                if tok_id in self.boundary_token_ids:
                    logits[b, t, 0] = -5.0
                    logits[b, t, 1] = 5.0
                else:
                    logits[b, t, 0] = 0.0
                    logits[b, t, 1] = low_logit

        class Output:
            def __init__(self, logits_tensor: torch.Tensor) -> None:
                self.logits = logits_tensor

        return Output(logits)


def test_multi_boundary_single_pass_and_sliding_window() -> None:
    """Splitter must extract ALL predicted boundaries in one pass and slide only when exceeding max_length."""
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)
    boundary_ids = set(tokenizer.convert_tokens_to_ids([".", "!", "?"]))
    model = MockBoundaryModel(boundary_token_ids=boundary_ids)

    splitter = NeuralSentenceSplitter(
        backbone="bert-base-cased",
        max_length=512,
        threshold=0.5,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
    )

    text = "First sentence is here. Second sentence follows! Third sentence ends?"
    sentences = splitter.split(text)
    assert sentences == [
        "First sentence is here.",
        "Second sentence follows!",
        "Third sentence ends?",
    ]
    # All 3 sentences fit in 512 tokens -> MUST require only 1 forward pass!
    assert model.call_count == 1

    # Now test sliding window when text exceeds max_length (max_length=14 forces multiple windows)
    model.call_count = 0
    splitter.max_length = 14
    long_text = (
        "Alpha beta gamma delta. Epsilon zeta eta theta. Iota kappa lambda mu. Nu xi omicron pi."
    )
    long_sents = splitter.split(long_text)
    assert long_sents == [
        "Alpha beta gamma delta.",
        "Epsilon zeta eta theta.",
        "Iota kappa lambda mu.",
        "Nu xi omicron pi.",
    ]
    assert model.call_count >= 2


def test_fallback_terminates_without_mid_word_cuts() -> None:
    """If a truncated window produces zero predictions >= threshold, fallback must terminate cleanly on word boundaries."""
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)
    model = MockBoundaryModel(boundary_token_ids=set(), default_prob_one=0.02)

    splitter = NeuralSentenceSplitter(
        backbone="bert-base-cased",
        max_length=16,
        threshold=0.5,
        min_fallback_threshold=0.15,
        char_buffer_size=200,
        device="cpu",
        model=model,
        tokenizer=tokenizer,
    )

    long_unpunctuated_text = " ".join([f"unbelievableword{i}" for i in range(25)])
    chunks = splitter.split(long_unpunctuated_text)

    assert len(chunks) >= 3
    # Joining chunks with space must reconstruct the exact input (no words split in half!)
    assert " ".join(chunks) == long_unpunctuated_text


def test_fit_and_from_latest_binary_end_to_end(tmp_path: Path) -> None:
    """Verify NeuralSentenceSplitter.fit() runs end-to-end and round-trips via save_binary / from_latest_binary."""
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)
    config = AutoConfig.from_pretrained(
        "bert-base-cased",
        num_labels=2,
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
    )
    tiny_model = AutoModelForTokenClassification.from_config(config)

    splitter = NeuralSentenceSplitter(
        backbone="bert-base-cased",
        max_length=128,
        device="cpu",
        model=tiny_model,
        tokenizer=tokenizer,
    )

    train_samples = [
        build_packed_sample(
            ["This is the first training sentence.", "Here is another training sentence."],
            tokenizer,
            128,
        ),
        build_packed_sample(
            [
                "We are testing the unified splitter class.",
                "It handles both training and inference.",
            ],
            tokenizer,
            128,
        ),
    ]
    val_samples = [
        build_packed_sample(
            ["This is a validation sentence.", "Second validation sentence right here."],
            tokenizer,
            128,
        ),
    ]
    train_ds = SentenceBoundaryDataset(train_samples)
    val_ds = SentenceBoundaryDataset(val_samples)

    fit_result = splitter.fit(
        train_ds,
        val_ds,
        training_config=TrainingConfig(
            num_train_epochs=1.0,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            calibrate_threshold=True,
        ),
    )
    assert "f1_boundary" in fit_result["metrics"]
    assert "exact_sentence_f1" in fit_result["metrics"]
    assert 0.1 <= splitter.threshold <= 0.95
    # Training samples are ~20 tokens -> calibrated max_length hits floor of 64 (<= 128)
    assert splitter.max_length == 64

    bin_path = tmp_path / "models" / "test_latest.safetensors"
    saved = splitter.save_binary(bin_path, include_architecture_config=True)
    assert saved == bin_path
    assert (bin_path.parent / "MODEL_CARD.md").is_file()

    reloaded = NeuralSentenceSplitter.from_latest_binary(tmp_path / "models", device="cpu")
    assert reloaded.backbone == "bert-base-cased"
    assert reloaded.max_length == 64
    assert reloaded.threshold == splitter.threshold
    assert isinstance(reloaded.split("Short test sentence."), list)


def test_save_binary_smart_path_resolution(tmp_path: Path, monkeypatch) -> None:
    """save_binary must support None, bare name (no ext / with ext), custom directory, and full file path."""
    monkeypatch.setenv("NSSP_HOME", str(tmp_path / "nssp_home"))
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)
    config = AutoConfig.from_pretrained(
        "bert-base-cased",
        num_labels=2,
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
    )
    tiny_model = AutoModelForTokenClassification.from_config(config)
    splitter = NeuralSentenceSplitter(
        backbone="bert-base-cased",
        max_length=128,
        device="cpu",
        model=tiny_model,
        tokenizer=tokenizer,
    )

    # 1. None -> ~/.nssp/models/{ts}_{backbone}/weights.safetensors
    p_default = splitter.save_binary(include_architecture_config=True)
    assert p_default.name == "weights.safetensors"
    assert p_default.parent.parent == (tmp_path / "nssp_home" / "models").resolve()

    # 2. Bare name without extension -> default run dir + .safetensors
    p_bare = splitter.save_binary("my_model", include_architecture_config=True)
    assert p_bare.name == "my_model.safetensors"
    assert p_bare.parent.parent == (tmp_path / "nssp_home" / "models").resolve()

    # 3. Bare name with extension -> default run dir + inferred format (.pt)
    p_bare_pt = splitter.save_binary("my_model.pt", include_architecture_config=True)
    assert p_bare_pt.name == "my_model.pt"
    assert p_bare_pt.is_file()

    # 4. Custom directory path (no extension) -> custom_dir/weights.safetensors
    custom_dir = tmp_path / "custom_export"
    p_dir = splitter.save_binary(custom_dir, include_architecture_config=True)
    assert p_dir == custom_dir / "weights.safetensors"
    assert p_dir.is_file()

    # Reload directly from the custom directory
    reloaded = NeuralSentenceSplitter.from_binary(custom_dir, device="cpu")
    assert reloaded.max_length == 128
