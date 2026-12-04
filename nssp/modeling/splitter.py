"""Unified TokenClassification model class handling fine-tuning, threshold calibration, serialization, and sliding-window inference."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    PrinterCallback,
    ProgressCallback,
    set_seed,
)

from nssp.config import TrainingConfig, get_default_models_dir
from nssp.data.dataset import SentenceBoundaryDataset
from nssp.modeling.callbacks import (
    EarlyStoppingWindowCallback,
    EpochSummaryLoggingCallback,
    SilentLogProgressCallback,
)
from nssp.modeling.metrics import (
    calibrate_effective_max_length,
    compute_exact_sentence_metrics,
    compute_token_boundary_metrics,
    find_best_threshold,
)
from nssp.modeling.model_card import generate_model_card
from nssp.modeling.serialization import (
    SUPPORTED_BINARY_EXTENSIONS,
    build_model_run_dir,
    find_latest_binary,
    load_binary,
    load_pretrained_cache_first,
    save_binary,
)
from nssp.modeling.trainer import WeightedTokenClassificationTrainer, compute_class_weights

logger = logging.getLogger(__name__)


class NeuralSentenceSplitter:
    """Backbone-agnostic Transformer model for sentence boundary detection (training + multi-boundary inference).

    Supports any HuggingFace cased Transformer compatible with `AutoModelForTokenClassification` and
    a Fast Tokenizer (`use_fast=True`), e.g. `bert-base-cased`, `roberta-base`, `answerdotai/ModernBERT-base`.
    """

    def __init__(
        self,
        backbone: str = "bert-base-cased",
        max_length: int = 512,
        threshold: float = 0.5,
        min_fallback_threshold: float = 0.15,
        char_buffer_size: int = 2500,
        device: str | torch.device | None = None,
        model: PreTrainedModel | torch.nn.Module | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        self.backbone = backbone
        self.max_length = max_length
        self.threshold = threshold
        self.min_fallback_threshold = min_fallback_threshold
        self.char_buffer_size = char_buffer_size
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )

        self.tokenizer: PreTrainedTokenizerBase = (
            tokenizer
            if tokenizer is not None
            else load_pretrained_cache_first(AutoTokenizer, backbone, use_fast=True)
        )
        if not self.tokenizer.is_fast:
            raise ValueError(
                "NeuralSentenceSplitter requires a Fast Tokenizer (use_fast=True) for offset_mapping."
            )

        if model is None:
            model_config = load_pretrained_cache_first(
                AutoConfig,
                backbone,
                num_labels=2,
                id2label={0: "O", 1: "B-SENT"},
                label2id={"O": 0, "B-SENT": 1},
            )
            self.model: PreTrainedModel | torch.nn.Module = load_pretrained_cache_first(
                AutoModelForTokenClassification,
                backbone,
                config=model_config,
                dtype=torch.float32,
            )
        else:
            self.model = model

        self.model.to(self.device)
        self.model.eval()
        self._special_ids = set(self.tokenizer.all_special_ids)
        self._last_fit_summary: dict[str, Any] | None = None

    @classmethod
    def from_binary(
        cls,
        binary_path: str | Path,
        backbone: str | None = None,
        device: str | torch.device | None = None,
    ) -> NeuralSentenceSplitter:
        """Instantiate `NeuralSentenceSplitter` from a single binary file (.safetensors, .pt, .bin)."""
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, metadata = load_binary(binary_path, backbone=backbone, device=resolved_device)
        resolved_backbone = str(metadata["backbone"])
        tokenizer = load_pretrained_cache_first(AutoTokenizer, resolved_backbone, use_fast=True)

        return cls(
            backbone=resolved_backbone,
            max_length=int(metadata.get("max_length", 512)),
            threshold=float(metadata.get("threshold", 0.5)),
            device=resolved_device,
            model=model,
            tokenizer=tokenizer,
        )

    @classmethod
    def from_latest_binary(
        cls,
        models_dir: str | Path | None = None,
        backbone: str | None = None,
        device: str | torch.device | None = None,
    ) -> NeuralSentenceSplitter:
        """Load the most recently modified binary checkpoint from `models_dir` (defaults to `~/.nssp/models`)."""
        latest_path = find_latest_binary(models_dir)
        return cls.from_binary(latest_path, backbone=backbone, device=device)

    def _resolve_save_path(self, path: str | Path | None) -> Path:
        """Resolve `save_binary` target path from None, bare filename, custom directory, or full file path."""
        if path is None:
            run_dir = build_model_run_dir(get_default_models_dir(), self.backbone)
            return run_dir / "weights.safetensors"

        p = Path(path)
        is_bare_name = len(p.parts) == 1 and not p.is_absolute()

        if is_bare_name:
            run_dir = build_model_run_dir(get_default_models_dir(), self.backbone)
            if p.suffix == "":
                return run_dir / f"{p.name}.safetensors"
            return run_dir / p.name

        # Explicit path (relative with subdirectories or absolute)
        if p.suffix == "":
            return p / "weights.safetensors"
        return p

    def save_binary(
        self,
        path: str | Path | None = None,
        extra_metadata: dict[str, Any] | None = None,
        include_architecture_config: bool = False,
        save_model_card: bool = True,
    ) -> Path:
        """Save model weights, metadata, and (after `fit()`) `MODEL_CARD.md`.

        Path resolution rules:
        - `path=None`: saves to `~/.nssp/models/{YYYY-mm-dd-HH-MM}_{backbone}/weights.safetensors`.
        - Bare name without extension (e.g. `"my_model"`): saves to default run dir as `my_model.safetensors`.
        - Bare name with extension (e.g. `"my_model.pt"`): saves to default run dir using that format.
        - Explicit directory path (e.g. `"custom/dir"`): saves to `custom/dir/weights.safetensors`.
        - Explicit file path (e.g. `"custom/dir/model.pt"`): saves directly to that path.
        """
        target_path = self._resolve_save_path(path)
        if target_path.suffix.lower() not in SUPPORTED_BINARY_EXTENSIONS:
            raise ValueError(
                f"Unsupported binary extension '{target_path.suffix}'. "
                f"Supported extensions: {SUPPORTED_BINARY_EXTENSIONS}"
            )

        merged_meta: dict[str, Any] = {}
        if self._last_fit_summary is not None:
            metrics = self._last_fit_summary["metrics"]
            merged_meta["f1_boundary"] = f"{metrics.get('f1_boundary', 0.0):.4f}"
            merged_meta["exact_sentence_f1"] = f"{metrics.get('exact_sentence_f1', 0.0):.4f}"
        if extra_metadata:
            merged_meta.update(extra_metadata)

        saved_path = save_binary(
            model=self.model,  # type: ignore[arg-type]
            path=target_path,
            backbone=self.backbone,
            threshold=self.threshold,
            max_length=self.max_length,
            extra_metadata=merged_meta or None,
            include_architecture_config=include_architecture_config,
        )

        if save_model_card and self._last_fit_summary is not None:
            card_path = saved_path.parent / "MODEL_CARD.md"
            generate_model_card(
                output_path=card_path,
                backbone=self.backbone,
                binary_path=saved_path,
                train_stats=self._last_fit_summary["train_stats"],
                val_stats=self._last_fit_summary["val_stats"],
                metrics=self._last_fit_summary["metrics"],
                training_args_summary=self._last_fit_summary["training_args_summary"],
            )
            logger.info("Generated Model Card at '%s'", card_path)

        return saved_path

    def fit(
        self,
        train_dataset: SentenceBoundaryDataset,
        val_dataset: SentenceBoundaryDataset,
        training_config: TrainingConfig | str | Path | None = None,
    ) -> dict[str, Any]:
        """Fine-tune `self.model` with weighted CrossEntropyLoss, calibrate `self.threshold` and `self.max_length`, and evaluate on val.

        Args:
            train_dataset: Prepared training `SentenceBoundaryDataset`.
            val_dataset: Prepared validation `SentenceBoundaryDataset`.
            training_config: `TrainingConfig` instance, path to a YAML config file, or None for defaults.

        Returns:
            Dictionary with `metrics` (token-level + end-to-end exact sentence F1), `class_weights`,
            calibrated `threshold`, and calibrated `max_length`.
        """
        if isinstance(training_config, str | Path):
            cfg = TrainingConfig.from_yaml(training_config)
        elif training_config is None:
            cfg = TrainingConfig()
        else:
            cfg = training_config
        set_seed(cfg.seed)

        class_weights = compute_class_weights(
            [s["labels"] for s in train_dataset.samples],
            smoothing=cfg.class_weight_smoothing,
            max_pos_weight=cfg.max_pos_weight,
        )

        # Ensure master weights are fp32 so PyTorch AMP GradScaler (fp16=True) never sees fp16 parameters
        self.model = self.model.float()

        hf_args = cfg.to_training_arguments(
            num_train_samples=len(train_dataset),
            device_type=self.device.type,
        )

        callbacks: list[Any] = [EpochSummaryLoggingCallback()]
        use_early_stopping = cfg.early_stopping_window is not None and cfg.early_stopping_window > 0
        if use_early_stopping:
            callbacks.append(
                EarlyStoppingWindowCallback(
                    window_steps=cfg.early_stopping_window,  # type: ignore[arg-type]
                    metric_name=cfg.early_stopping_metric,
                )
            )

        steps_per_epoch = max(1, math.ceil(len(train_dataset) / cfg.per_device_train_batch_size))
        total_steps = max(1, int(steps_per_epoch * cfg.num_train_epochs))

        effective_precision = "bf16" if hf_args.bf16 else ("fp16" if hf_args.fp16 else "fp32")

        logger.info(
            "Starting fine-tuning | backbone=%s | device=%s | precision=%s | epochs=%.1f | batch_size=%d | "
            "lr=%g | total_steps=%d | warmup_steps=%d | class_weights=%s | early_stopping=%s",
            self.backbone,
            self.device,
            effective_precision,
            cfg.num_train_epochs,
            cfg.per_device_train_batch_size,
            cfg.learning_rate,
            total_steps,
            hf_args.warmup_steps,
            [round(float(w), 4) for w in class_weights.tolist()],
            f"{cfg.early_stopping_metric}(window={cfg.early_stopping_window})"
            if use_early_stopping
            else "off",
        )

        data_collator = DataCollatorForTokenClassification(tokenizer=self.tokenizer, padding=True)

        trainer = WeightedTokenClassificationTrainer(
            model=self.model,
            args=hf_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_token_boundary_metrics,
            class_weights=class_weights,
            callbacks=callbacks,
        )
        # Replace default HF JSON-dict printers with clean progress bar + EpochSummaryLoggingCallback
        trainer.remove_callback(PrinterCallback)
        trainer.remove_callback(ProgressCallback)
        trainer.add_callback(SilentLogProgressCallback())

        trainer.train()

        # Predict on full validation set before syncing model device (single pass for calibration + token metrics)
        logger.info("Running validation prediction on %d blocks...", len(val_dataset))
        val_pred = trainer.predict(val_dataset)

        # Sync best model back onto self.device and switch to eval mode
        if trainer.model is not None:
            self.model = trainer.model  # type: ignore[assignment]
        self.model.to(self.device)
        self.model.eval()
        default_metrics = compute_token_boundary_metrics(
            (val_pred.predictions, val_pred.label_ids), threshold=0.5
        )
        if cfg.calibrate_threshold:
            best_thr, token_metrics = find_best_threshold(val_pred.predictions, val_pred.label_ids)
            self.threshold = best_thr
            logger.info(
                "Threshold calibrated: 0.50 (F1=%.4f, P=%.4f, R=%.4f) -> %.2f (F1=%.4f, P=%.4f, R=%.4f)",
                default_metrics["f1_boundary"],
                default_metrics["precision_boundary"],
                default_metrics["recall_boundary"],
                best_thr,
                token_metrics["f1_boundary"],
                token_metrics["precision_boundary"],
                token_metrics["recall_boundary"],
            )
        else:
            token_metrics = compute_token_boundary_metrics(
                (val_pred.predictions, val_pred.label_ids), threshold=self.threshold
            )

        cleaned_metrics: dict[str, float] = dict(token_metrics)
        if val_pred.metrics and "test_loss" in val_pred.metrics:
            cleaned_metrics["loss"] = float(val_pred.metrics["test_loss"])

        # Calibrate effective inference max_length from observed training sequence lengths
        if cfg.max_length_percentile is not None:
            train_lengths = [len(s["input_ids"]) for s in train_dataset.samples]
            prev_max_len = self.max_length
            self.max_length = calibrate_effective_max_length(
                train_lengths,
                current_max_length=self.max_length,
                percentile=cfg.max_length_percentile,
            )
            logger.info(
                "Max length calibrated from train distribution (p%.0f, max=%d): %d -> %d",
                cfg.max_length_percentile,
                max(train_lengths) if train_lengths else 0,
                prev_max_len,
                self.max_length,
            )

        # End-to-end multi-boundary sentence splitting evaluation on ALL validation blocks
        logger.info(
            "Evaluating end-to-end sentence splitting on %d validation blocks (threshold=%.2f, max_length=%d)...",
            len(val_dataset),
            self.threshold,
            self.max_length,
        )
        predicted_lists = [self.split(sample["text"]) for sample in val_dataset.samples]
        gold_lists = [sample["sentences"] for sample in val_dataset.samples]
        e2e_metrics = compute_exact_sentence_metrics(predicted_lists, gold_lists)
        cleaned_metrics.update(e2e_metrics)
        logger.info(
            "Validation E2E results | exact_sentence_f1=%.4f | precision=%.4f | recall=%.4f",
            e2e_metrics["exact_sentence_f1"],
            e2e_metrics["exact_sentence_precision"],
            e2e_metrics["exact_sentence_recall"],
        )

        class_weights_list = [round(float(w), 4) for w in class_weights.tolist()]
        self._last_fit_summary = {
            "train_stats": train_dataset.stats,
            "val_stats": val_dataset.stats,
            "metrics": cleaned_metrics,
            "training_args_summary": {
                "backbone": self.backbone,
                "max_length": self.max_length,
                "precision": cfg.precision,
                "num_train_epochs": cfg.num_train_epochs,
                "batch_size": cfg.per_device_train_batch_size,
                "learning_rate": cfg.learning_rate,
                "early_stopping_metric": cfg.early_stopping_metric,
                "early_stopping_window": cfg.early_stopping_window,
                "class_weights": class_weights_list,
                "inference_threshold": self.threshold,
            },
        }

        return {
            "metrics": cleaned_metrics,
            "class_weights": class_weights_list,
            "threshold": self.threshold,
            "max_length": self.max_length,
        }

    def _slice_char_buffer(self, remaining_text: str, char_buf: int) -> tuple[str, bool]:
        """Slice up to `char_buf` chars without cutting mid-word whenever whitespace is available."""
        if len(remaining_text) <= char_buf:
            return remaining_text, False

        cut = remaining_text.rfind(" ", 0, char_buf)
        if cut > char_buf // 2:
            return remaining_text[:cut], True
        return remaining_text[:char_buf], True

    @staticmethod
    def _safe_word_boundary_cut(text: str, char_end: int) -> int:
        """Back off to the nearest whitespace before `char_end` so hard fallback avoids cutting mid-word."""
        if char_end >= len(text) or text[char_end : char_end + 1].isspace():
            return char_end
        ws_pos = text.rfind(" ", 0, char_end)
        if ws_pos > 0:
            return ws_pos
        return max(char_end, 1)

    @torch.no_grad()
    def split(self, text: str) -> list[str]:
        """Split arbitrarily long text using multi-boundary sliding-window inference.

        In each forward pass (single tokenization, up to `self.max_length` tokens):
        1. Collects ALL content tokens with `P(y_t = 1) >= self.threshold`.
        2. If the window was truncated, ignores a boundary right on the truncated final token
           (if earlier boundaries exist) so that the incomplete trailing sentence is processed
           in the next window with full right context.
        3. Slices out every complete sentence up to the last accepted boundary and advances
           `remaining_text` to the leftover tail.
        4. If the entire remaining text fit in the window (not truncated), emits any trailing
           text immediately and stops.
        5. If the window was truncated and no boundary exceeded `self.threshold`, applies a 2-tier
           anti-loop fallback (soft argmax >= `min_fallback_threshold`, else word-safe hard cut).
        """
        remaining_text = text.strip()
        if not remaining_text:
            return []

        sentences: list[str] = []
        char_buf = max(self.char_buffer_size, self.max_length * 4)

        while remaining_text:
            chunk, was_char_sliced = self._slice_char_buffer(remaining_text, char_buf)

            # Single tokenization pass
            encoded = self.tokenizer(
                chunk,
                max_length=self.max_length,
                truncation=True,
                return_offsets_mapping=True,
                add_special_tokens=True,
                return_tensors="pt",
            )

            offsets = encoded["offset_mapping"][0].tolist()
            raw_ids = encoded["input_ids"][0].tolist()

            valid_indices: list[int] = [
                idx
                for idx, (tok_id, (start_c, end_c)) in enumerate(zip(raw_ids, offsets, strict=True))
                if end_c > start_c and tok_id not in self._special_ids
            ]

            if not valid_indices:
                sentences.append(remaining_text)
                break

            last_valid_end = int(offsets[valid_indices[-1]][1])
            was_truncated = was_char_sliced or (last_valid_end < len(chunk.rstrip()))

            model_inputs = {
                k: v.to(self.device) for k, v in encoded.items() if k != "offset_mapping"
            }
            outputs = self.model(**model_inputs)
            probs_one = torch.softmax(outputs.logits[0], dim=-1)[:, 1].cpu().tolist()

            # Find ALL boundary tokens predicted as 1 in this window
            boundary_indices = [idx for idx in valid_indices if probs_one[idx] >= self.threshold]

            # If truncated, defer a boundary on the very last truncated token when earlier boundaries exist
            if (
                was_truncated
                and len(boundary_indices) > 1
                and boundary_indices[-1] == valid_indices[-1]
            ):
                boundary_indices = boundary_indices[:-1]

            if boundary_indices:
                prev_char = 0
                for b_idx in boundary_indices:
                    end_char = int(offsets[b_idx][1])
                    if end_char <= prev_char:
                        continue
                    extracted = remaining_text[prev_char:end_char].strip()
                    if extracted:
                        sentences.append(extracted)
                    prev_char = end_char

                if not was_truncated:
                    # Whole remaining_text fit in one window: emit any leftover tail and finish
                    tail = remaining_text[prev_char:].strip()
                    if tail:
                        sentences.append(tail)
                    break

                remaining_text = remaining_text[prev_char:].lstrip()
                continue

            # No boundary exceeded self.threshold
            if not was_truncated:
                sentences.append(remaining_text.strip())
                break

            # Truncated window with zero predictions >= threshold -> 2-tier anti-loop fallback
            best_idx = max(valid_indices, key=lambda i: probs_one[i])
            if probs_one[best_idx] >= self.min_fallback_threshold:
                split_char = max(int(offsets[best_idx][1]), 1)
            else:
                split_char = self._safe_word_boundary_cut(remaining_text, last_valid_end)

            extracted = remaining_text[:split_char].strip()
            if extracted:
                sentences.append(extracted)
            remaining_text = remaining_text[split_char:].lstrip()

        return sentences
