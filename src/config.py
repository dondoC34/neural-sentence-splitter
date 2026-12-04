"""Pydantic configuration schema, YAML loader, and Hugging Face `TrainingArguments` builder."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.fields import FieldInfo
from transformers import TrainingArguments

logger = logging.getLogger(__name__)

NSSP_HOME_ENV_VAR = "NSSP_HOME"


def get_nssp_home() -> Path:
    """Return the base directory for `nssp` trained models and checkpoints.

    Defaults to ``~/.nssp`` and can be overridden via the ``NSSP_HOME`` environment variable.
    """
    env_home = os.environ.get(NSSP_HOME_ENV_VAR)
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".nssp").resolve()


def get_default_models_dir() -> Path:
    """Return the default directory where trained models are saved (``<NSSP_HOME>/models``)."""
    return get_nssp_home() / "models"


def get_default_checkpoints_dir() -> Path:
    """Return the default directory for intermediate Trainer checkpoints (``<NSSP_HOME>/checkpoints``)."""
    return get_nssp_home() / "checkpoints"


def is_native_bf16_supported() -> bool:
    """Return True only if CUDA is available and the GPU supports bfloat16 natively in hardware (Ampere / SM80+)."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def load_yaml(file_path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its dictionary content."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"YAML configuration file not found at: {path}")

    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping at '{path}', got {type(data).__name__}.")
    return data


class TrainingConfig(BaseModel):
    """Pydantic configuration model for fine-tuning `NeuralSentenceSplitter`.

    Serves as the single source of truth for all training hyperparameters and validation.
    Can be instantiated directly in Python, built from a dictionary (`from_dict`), or loaded
    from a YAML file (`from_yaml`, default `configs/training_config.yml`) with optional overrides.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # Dataset & Sequence Settings
    max_length: int = Field(default=512, ge=32)
    min_sentence_words: int = Field(default=4, ge=0)
    val_split: float = Field(default=0.2, gt=0.0, lt=1.0)

    # Export Settings
    weights_format: Literal["safetensors", "pt", "bin"] = "safetensors"

    # Batching & Optimization
    num_train_epochs: float = Field(default=6.0, gt=0.0)
    per_device_train_batch_size: int = Field(default=8, ge=1)
    per_device_eval_batch_size: int = Field(default=32, ge=1)
    precision: Literal["fp32", "fp16", "bf16"] = "fp16"
    learning_rate: float = Field(default=3e-5, gt=0.0)
    lr_scheduler_type: str = "linear"
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)

    # Class Imbalance Weighting
    class_weight_smoothing: Literal["sqrt", "linear", "none"] = "sqrt"
    max_pos_weight: float = Field(default=10.0, ge=1.0)

    # Post-training Calibration
    calibrate_threshold: bool = True
    # Percentile of training token lengths used to cap inference max_length (None/null disables calibration).
    max_length_percentile: float | None = Field(default=95.0, gt=0.0, le=100.0)

    # Early Stopping (in-memory CPU snapshot via EarlyStoppingWindowCallback)
    early_stopping_window: int | None = Field(default=2, ge=1)
    early_stopping_metric: str = "eval_loss"

    # Reproducibility
    seed: int = 42

    @staticmethod
    def _format_field_default(field_info: FieldInfo) -> Any:
        if field_info.default_factory is not None:
            return field_info.default_factory()  # type: ignore[call-arg]
        return field_info.default

    @model_validator(mode="before")
    @classmethod
    def _reject_unknown_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            unknown = sorted(set(data.keys()) - set(cls.model_fields.keys()))
            if unknown:
                accepted = ", ".join(
                    f"{name}={cls._format_field_default(info)!r}"
                    for name, info in cls.model_fields.items()
                )
                raise ValueError(
                    f"Unrecognized configuration key(s): {', '.join(unknown)}. "
                    f"Accepted keys and their defaults: {accepted}"
                )
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None = None, **overrides: Any) -> TrainingConfig:
        """Instantiate `TrainingConfig` from a partial or empty dictionary with optional overrides."""
        merged: dict[str, Any] = dict(data) if data is not None else {}
        merged.update(overrides)
        return cls.model_validate(merged)

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path = "configs/training_config.yml",
        **overrides: Any,
    ) -> TrainingConfig:
        """Load configuration from a YAML file, with optional keyword overrides."""
        raw_dict = load_yaml(yaml_path)
        return cls.from_dict(raw_dict, **overrides)

    def to_training_arguments(
        self,
        num_train_samples: int,
        device_type: str = "cuda",
        output_dir: str | Path | None = None,
    ) -> TrainingArguments:
        """Convert configuration fields into a Hugging Face `TrainingArguments` instance."""
        resolved_output_dir = (
            str(output_dir) if output_dir is not None else str(get_default_checkpoints_dir())
        )
        use_cpu = device_type == "cpu"
        use_fp16 = False
        use_bf16 = False

        if use_cpu:
            if self.precision != "fp32":
                logger.warning(
                    "Precision '%s' requested on CPU; falling back to 'fp32'.",
                    self.precision,
                )
        elif device_type == "cuda":
            if self.precision == "fp16":
                use_fp16 = True
            elif self.precision == "bf16":
                if not is_native_bf16_supported():
                    logger.warning(
                        "Precision 'bf16' requested on a GPU without native hardware bf16 support; "
                        "PyTorch may use slower software emulation (consider 'fp16' on Turing GPUs)."
                    )
                use_bf16 = True

        use_early_stopping = (
            self.early_stopping_window is not None and self.early_stopping_window > 0
        )

        steps_per_epoch = max(1, math.ceil(num_train_samples / self.per_device_train_batch_size))
        total_steps = max(1, int(steps_per_epoch * self.num_train_epochs))
        warmup_steps = (
            max(1, int(round(total_steps * self.warmup_ratio))) if self.warmup_ratio > 0.0 else 0
        )

        greater_is_better = "loss" not in self.early_stopping_metric.lower()

        return TrainingArguments(
            output_dir=resolved_output_dir,
            num_train_epochs=self.num_train_epochs,
            per_device_train_batch_size=self.per_device_train_batch_size,
            per_device_eval_batch_size=self.per_device_eval_batch_size,
            learning_rate=self.learning_rate,
            lr_scheduler_type=self.lr_scheduler_type,
            warmup_steps=warmup_steps,
            weight_decay=self.weight_decay,
            max_grad_norm=self.max_grad_norm,
            eval_strategy="epoch",
            logging_strategy="epoch",
            save_strategy="no" if use_early_stopping else "epoch",
            load_best_model_at_end=not use_early_stopping,
            metric_for_best_model=self.early_stopping_metric,
            greater_is_better=greater_is_better,
            save_total_limit=1,
            use_cpu=use_cpu,
            fp16=use_fp16,
            bf16=use_bf16,
            dataloader_pin_memory=(device_type == "cuda"),
            seed=self.seed,
            report_to="none",
        )
