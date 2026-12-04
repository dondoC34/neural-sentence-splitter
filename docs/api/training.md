# Training, Callbacks & Metrics

Weighted `CrossEntropyLoss` trainer, in-memory early stopping, clean per-epoch logging, boundary metrics, and post-training calibration helpers.

---

## Trainer & Loss

::: nssp.modeling.trainer.WeightedTokenClassificationTrainer

::: nssp.modeling.trainer.compute_class_weights

::: nssp.modeling.trainer.compute_weighted_token_loss

---

## Callbacks

::: nssp.modeling.callbacks.EarlyStoppingWindowCallback

::: nssp.modeling.callbacks.EpochSummaryLoggingCallback

::: nssp.modeling.callbacks.SilentLogProgressCallback

---

## Metrics & Calibration

::: nssp.modeling.metrics.compute_token_boundary_metrics

::: nssp.modeling.metrics.find_best_threshold

::: nssp.modeling.metrics.calibrate_effective_max_length

::: nssp.modeling.metrics.compute_exact_sentence_metrics
