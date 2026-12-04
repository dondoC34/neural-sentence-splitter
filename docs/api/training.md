# Training, Callbacks & Metrics

Weighted `CrossEntropyLoss` trainer, in-memory early stopping, clean per-epoch logging, boundary metrics, and post-training calibration helpers.

---

## Trainer & Loss

::: src.modeling.trainer.WeightedTokenClassificationTrainer

::: src.modeling.trainer.compute_class_weights

::: src.modeling.trainer.compute_weighted_token_loss

---

## Callbacks

::: src.modeling.callbacks.EarlyStoppingWindowCallback

::: src.modeling.callbacks.EpochSummaryLoggingCallback

::: src.modeling.callbacks.SilentLogProgressCallback

---

## Metrics & Calibration

::: src.modeling.metrics.compute_token_boundary_metrics

::: src.modeling.metrics.find_best_threshold

::: src.modeling.metrics.calibrate_effective_max_length

::: src.modeling.metrics.compute_exact_sentence_metrics
