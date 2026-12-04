# Customized Fine-Tuning

This guide covers tailoring `TrainingConfig`, selecting the right backbone, tuning calibration, and controlling early stopping.

---

## Choosing a Backbone

`NeuralSentenceSplitter` works with any Hugging Face cased encoder supporting `AutoModelForTokenClassification` and `use_fast=True`:

| Backbone | Params | Positional Encoding | Recommended `max_length_percentile` |
| :--- | :---: | :--- | :--- |
| **`answerdotai/ModernBERT-base`** | ~149M | RoPE + Local/Global Attention | `null` (no absolute position decay) |
| **`microsoft/deberta-v3-base`** | ~184M | Disentangled Relative Bias | `null` |
| **`bert-base-cased`** | ~110M | Learned Absolute (`0..511`) | `95.0` (prevents OOD tail positions) |
| **`roberta-base`** | ~125M | Learned Absolute (`0..511`) | `95.0` |

---

## Customizing via YAML (`configs/training_config.yml`)

Create a custom YAML file (e.g., `configs/modernbert.yml`) with only the fields you want to override: all omitted fields inherit `TrainingConfig` defaults:

```yaml
num_train_epochs: 6.0
per_device_train_batch_size: 8
learning_rate: 3.0e-5
precision: "fp16"
max_length_percentile: null   # ModernBERT uses RoPE
early_stopping_window: 2
early_stopping_metric: "eval_loss"
weights_format: "safetensors"
```

Run via CLI:

```bash
uv run nssp train \
  --data dataset/full \
  --model answerdotai/ModernBERT-base \
  --config configs/modernbert.yml
```

Or pass the YAML path directly to `splitter.fit(...)` in Python:

```python
splitter.fit(train_ds, val_ds, training_config="configs/modernbert.yml")
```

---

## Threshold Calibration & Class Imbalance

Sentence boundary tokens (`label == 1`) account for only **~4–6%** of all tokens. `WeightedTokenClassificationTrainer` applies `CrossEntropyLoss(weight=[1.0, w_1])` where $w_1 = \sqrt{N_0 / N_1} \approx 4.5$.

Because class weighting shifts predicted log-odds upward by $+\ln(w_1)$, a naive `0.50` threshold can cause over-splitting. When `calibrate_threshold: true` (default), `find_best_threshold()` grid-searches thresholds from `0.10` to `0.95` on the validation set after training and saves the optimal threshold directly inside `weights.<ext>` metadata.

---

## In-Memory Early Stopping (`EarlyStoppingWindowCallback`)

When `early_stopping_window` is set (default `2` consecutive evaluations on `eval_loss`):

- Whenever `eval_loss` improves, trainable parameters are snapshotted on CPU RAM (`save_strategy="no"`, avoiding gigabytes of disk checkpoint I/O).
- If `eval_loss` fails to improve for `early_stopping_window` consecutive epochs, training stops early and `on_train_end` restores the best weights in-place before threshold calibration and binary export.
- Set `early_stopping_window: null` to disable early stopping and revert to standard Hugging Face epoch checkpointing.
