"""Custom Hugging Face `TrainerCallback` implementations for sentence splitter fine-tuning."""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import (
    ProgressCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


class SilentLogProgressCallback(ProgressCallback):
    """Keeps the tqdm progress bar while suppressing HuggingFace's raw JSON dict prints in `on_log`."""

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs=None,
        **kwargs,
    ) -> None:
        return


class EpochSummaryLoggingCallback(TrainerCallback):
    """Logs a single clean, human-readable summary line via `logger.info` at the end of each epoch."""

    def __init__(self) -> None:
        self._last_train_loss: float | None = None
        self._last_lr: float | None = None

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        if "loss" in logs:
            self._last_train_loss = float(logs["loss"])
        if "learning_rate" in logs:
            self._last_lr = float(logs["learning_rate"])

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if not metrics:
            return
        epoch_num = int(round(state.epoch)) if state.epoch is not None else 0
        total_epochs = int(args.num_train_epochs)
        train_loss_str = (
            f"{self._last_train_loss:.4f}" if self._last_train_loss is not None else "n/a"
        )
        val_loss = metrics.get("eval_loss")
        val_loss_str = f"{float(val_loss):.4f}" if val_loss is not None else "n/a"
        val_f1 = float(metrics.get("eval_f1_boundary", 0.0))
        val_p = float(metrics.get("eval_precision_boundary", 0.0))
        val_r = float(metrics.get("eval_recall_boundary", 0.0))
        lr_str = f"{self._last_lr:.2e}" if self._last_lr is not None else "n/a"

        logger.info(
            "Epoch %d/%d (step %d) | train_loss=%s | val_loss=%s | val_f1=%.4f (P=%.4f, R=%.4f) | lr=%s",
            epoch_num,
            total_epochs,
            state.global_step,
            train_loss_str,
            val_loss_str,
            val_f1,
            val_p,
            val_r,
            lr_str,
        )


class EarlyStoppingWindowCallback(TrainerCallback):
    """Stops training when a validation metric fails to improve for `window_steps` consecutive evaluations.

    Snapshots trainable (`requires_grad=True`) parameters on CPU whenever a new best
    metric is observed, and restores them onto `model` at the end of training.
    """

    def __init__(self, window_steps: int = 3, metric_name: str = "eval_loss") -> None:
        if window_steps <= 0:
            raise ValueError(f"`window_steps` must be > 0, got {window_steps}.")
        self.window_steps = window_steps
        self.metric_name = metric_name if metric_name.startswith("eval_") else f"eval_{metric_name}"
        # Losses improve by decreasing; score metrics (f1, precision, accuracy, etc.) improve by increasing.
        self.greater_is_better = "loss" not in self.metric_name.lower()
        self.best_metric: float = float("-inf") if self.greater_is_better else float("inf")
        self.best_step: int = 0
        self.no_improvement_evals: int = 0
        self.best_trainable_state: dict[str, torch.Tensor] | None = None
        self._training_ended: bool = False

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, float] | None = None,
        model: torch.nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        if self._training_ended:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not metrics or self.metric_name not in metrics:
            logger.warning(
                "EarlyStoppingWindowCallback: metric '%s' missing from eval metrics; skipping.",
                self.metric_name,
            )
            return

        value = float(metrics[self.metric_name])
        improved = value > self.best_metric if self.greater_is_better else value < self.best_metric

        if improved:
            self.best_metric = value
            self.best_step = state.global_step
            self.no_improvement_evals = 0
            if model is not None:
                self.best_trainable_state = {
                    name: param.detach().cpu().clone()
                    for name, param in model.named_parameters()
                    if param.requires_grad
                }
            logger.info(
                "EarlyStopping: new best %s=%.4f at step %d.",
                self.metric_name,
                self.best_metric,
                self.best_step,
            )
        else:
            self.no_improvement_evals += 1
            logger.info(
                "EarlyStopping: no improvement on %s=%.4f (%d/%d evals without improvement; best=%.4f at step %d).",
                self.metric_name,
                value,
                self.no_improvement_evals,
                self.window_steps,
                self.best_metric,
                self.best_step,
            )
            if self.no_improvement_evals >= self.window_steps:
                logger.info(
                    "EarlyStopping triggered at step %d: '%s' did not improve for %d consecutive "
                    "evaluations (best=%.4f at step %d).",
                    state.global_step,
                    self.metric_name,
                    self.no_improvement_evals,
                    self.best_metric,
                    self.best_step,
                )
                control.should_training_stop = True

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: torch.nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        self._training_ended = True
        if model is None or self.best_trainable_state is None:
            return

        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.best_trainable_state:
                    saved = self.best_trainable_state[name]
                    param.data.copy_(saved.to(device=param.device, dtype=param.dtype))

        logger.info(
            "EarlyStopping: restored best trainable weights from step %d (%s=%.4f).",
            self.best_step,
            self.metric_name,
            self.best_metric,
        )
