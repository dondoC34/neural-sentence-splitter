"""Unit tests for Pydantic TrainingConfig, YAML loading, validation, and TrainingArguments builder."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from nssp.cli import build_parser, print_cuda_info
from nssp.config import (
    NSSP_HOME_ENV_VAR,
    TrainingConfig,
    get_default_checkpoints_dir,
    get_default_models_dir,
    get_nssp_home,
)
from nssp.help_tables import get_combined_help_tables
from nssp.modeling.serialization import find_latest_binary


def test_training_config_python_instantiation_and_from_dict() -> None:
    """TrainingConfig must work directly as a Python object and via from_dict with overrides."""
    cfg = TrainingConfig(
        num_train_epochs=4.0,
        learning_rate=2e-5,
        early_stopping_window=None,
        max_length_percentile=None,
    )
    assert cfg.num_train_epochs == 4.0
    assert cfg.learning_rate == 2e-5
    assert cfg.early_stopping_window is None
    assert cfg.max_length_percentile is None

    cfg2 = TrainingConfig.from_dict({"per_device_train_batch_size": 4}, learning_rate=5e-5)
    assert cfg2.per_device_train_batch_size == 4
    assert cfg2.learning_rate == 5e-5


def test_training_config_from_yaml_and_overrides() -> None:
    """TrainingConfig.from_yaml must load configs/training_config.yml and apply keyword overrides."""
    cfg = TrainingConfig.from_yaml("configs/training_config.yml", num_train_epochs=2.0, seed=123)
    assert cfg.num_train_epochs == 2.0
    assert cfg.seed == 123
    assert cfg.early_stopping_metric == "eval_loss"
    assert cfg.calibrate_threshold is True
    assert cfg.max_length_percentile == 95.0


def test_training_config_rejects_unknown_keys_and_invalid_values(tmp_path: Path) -> None:
    """Unknown keys and out-of-range values must raise ValidationError."""
    with pytest.raises(ValidationError, match="Unrecognized configuration key"):
        TrainingConfig.from_dict({"typo_param": 123})

    with pytest.raises(ValidationError):
        TrainingConfig(learning_rate=-1e-5)

    with pytest.raises(ValidationError):
        TrainingConfig(max_length_percentile=105.0)

    bad_yaml = tmp_path / "bad.yml"
    bad_yaml.write_text("non_existent_key: true\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="Unrecognized configuration key"):
        TrainingConfig.from_yaml(bad_yaml)


def test_to_training_arguments_computes_warmup_and_device_flags() -> None:
    """to_training_arguments must compute warmup_steps and honor precision ('fp32', 'fp16', 'bf16') per device."""
    cfg = TrainingConfig(
        num_train_epochs=5.0,
        per_device_train_batch_size=8,
        warmup_ratio=0.1,
        early_stopping_window=2,
        precision="fp16",
    )
    # On CPU, fp16 falls back safely to fp32
    hf_args_cpu = cfg.to_training_arguments(num_train_samples=80, device_type="cpu")
    assert hf_args_cpu.warmup_steps == 5
    assert hf_args_cpu.use_cpu is True
    assert hf_args_cpu.fp16 is False
    assert hf_args_cpu.bf16 is False
    assert hf_args_cpu.save_strategy.value == "no"
    assert hf_args_cpu.load_best_model_at_end is False

    # On CUDA, fp32 disables AMP explicitly while fp16 enables fp16
    hf_args_fp32 = TrainingConfig(precision="fp32").to_training_arguments(
        num_train_samples=80, device_type="cuda"
    )
    assert hf_args_fp32.fp16 is False
    assert hf_args_fp32.bf16 is False

    hf_args_fp16 = TrainingConfig(precision="fp16").to_training_arguments(
        num_train_samples=80, device_type="cuda"
    )
    assert hf_args_fp16.fp16 is True
    assert hf_args_fp16.bf16 is False


def test_nssp_cli_simplified_parser() -> None:
    """Simplified `nssp` CLI parser must accept train/split/info with minimal user-friendly flags."""
    parser = build_parser()

    train_args = parser.parse_args(
        [
            "train",
            "--model",
            "answerdotai/ModernBERT-base",
            "--data",
            "dataset/tiny",
            "--config",
            "configs/training_config.yml",
            "--epochs",
            "2",
        ]
    )
    assert train_args.command == "train"
    assert train_args.model == "answerdotai/ModernBERT-base"
    assert train_args.data == "dataset/tiny"
    assert train_args.config == "configs/training_config.yml"
    assert train_args.epochs == 2.0

    # --config defaults to None; --data is required
    train_minimal = parser.parse_args(["train", "--data", "dataset/tiny"])
    assert train_minimal.config is None
    with pytest.raises(SystemExit):
        parser.parse_args(["train"])

    split_args = parser.parse_args(["split", "--text", "Hello world. How are you?"])
    assert split_args.command == "split"
    assert split_args.text == "Hello world. How are you?"
    assert split_args.model is None

    info_args = parser.parse_args(["info"])
    assert info_args.command == "info"

    docs_args = parser.parse_args(["docs", "start", "--port", "8080", "--no-open"])
    assert docs_args.command == "docs"
    assert docs_args.docs_subcommand == "start"
    assert docs_args.port == 8080
    assert docs_args.no_open is True

    help_text = get_combined_help_tables()
    assert "NSSP TRAIN" in help_text
    assert "NSSP SPLIT" in help_text
    assert "NSSP DOCS" in help_text
    print_cuda_info()


def test_nssp_home_default_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default home must resolve to ~/.nssp/models and respect NSSP_HOME env var override."""
    monkeypatch.delenv(NSSP_HOME_ENV_VAR, raising=False)
    assert get_nssp_home() == (Path.home() / ".nssp").resolve()
    assert get_default_models_dir() == (Path.home() / ".nssp" / "models").resolve()
    assert get_default_checkpoints_dir() == (Path.home() / ".nssp" / "checkpoints").resolve()

    custom_home = tmp_path / "custom_nssp_home"
    monkeypatch.setenv(NSSP_HOME_ENV_VAR, str(custom_home))
    assert get_nssp_home() == custom_home.resolve()
    assert get_default_models_dir() == (custom_home / "models").resolve()

    # find_latest_binary(None) must automatically resolve inside NSSP_HOME/models
    run_dir = get_default_models_dir() / "2026-11-30-11-15_bert-base-cased"
    run_dir.mkdir(parents=True)
    dummy_weights = run_dir / "weights.safetensors"
    dummy_weights.write_bytes(b"test")
    assert find_latest_binary() == dummy_weights
