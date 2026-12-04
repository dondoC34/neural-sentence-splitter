# Configuration

All dataset, fine-tuning, calibration, and export hyperparameters are defined in a single Pydantic v2 schema: **`TrainingConfig`** ([`nssp/config.py`](https://github.com/dondoC34/neural-sentence-splitter/blob/main/nssp/config.py)).

- `extra="forbid"` rejects unrecognized keys immediately with a helpful list of accepted fields and defaults.
- `validate_assignment=True` validates field constraints even if mutated after instantiation.
- No external YAML file is required: built-in defaults work out of the box even when `nssp` is installed as a package.

---

## Reference YAML (`configs/training_config.yml`)

```yaml
# Dataset & Sequence Settings
max_length: 512
min_sentence_words: 4
val_split: 0.2

# Export Settings ('safetensors', 'pt', or 'bin')
weights_format: "safetensors"

# Batching & Optimization (tuned for 8 GB GPU VRAM)
num_train_epochs: 6.0
per_device_train_batch_size: 8
per_device_eval_batch_size: 32

# Numerical precision on CUDA: 'fp16' (default, Turing/RTX 20xx),
# 'bf16' (Ampere+/RTX 30xx+), or 'fp32'. Automatically 'fp32' on CPU.
precision: "fp16"

learning_rate: 3.0e-5
lr_scheduler_type: "linear"
warmup_ratio: 0.1
weight_decay: 0.01
max_grad_norm: 1.0

# Class Imbalance Weighting ('sqrt', 'linear', or 'none')
class_weight_smoothing: "sqrt"
max_pos_weight: 10.0

# Post-training Calibration
calibrate_threshold: true
max_length_percentile: 95.0  # set to null to disable (recommended for RoPE backbones)

# Early Stopping (in-memory CPU best-weights snapshot)
early_stopping_window: 2     # set to null to disable
early_stopping_metric: "eval_loss"

seed: 42
```

---

## Loading & Overriding `TrainingConfig`

```python
from nssp import TrainingConfig

# 1. Built-in defaults
cfg = TrainingConfig()

# 2. Direct Python instantiation
cfg = TrainingConfig(num_train_epochs=4, precision="bf16", max_length_percentile=None)

# 3. From YAML with keyword overrides
cfg = TrainingConfig.from_yaml("configs/training_config.yml", num_train_epochs=3, seed=123)
```

---

## Precision Selection (`fp16` vs `bf16` vs `fp32`)

- **`fp16`** *(default)*: Uses PyTorch AMP (`GradScaler` + `fp32` master weights). Optimal on Turing GPUs (e.g., RTX 2070 Super) where native hardware `bf16` is unavailable.
- **`bf16`**: Optimal on Ampere+ GPUs (RTX 30xx/40xx, A100, L4): same exponent range as `fp32` with no `GradScaler` needed. If requested on a GPU without native hardware `bf16`, `nssp` logs a warning.
- **`fp32`**: Full single precision (always used automatically on CPU).

!!! note "Automatic `fp32` Master Weights"
    Some Hugging Face checkpoints (such as `microsoft/deberta-v3-base`) store weights in `float16`. `NeuralSentenceSplitter` automatically loads pretrained weights in `float32` so PyTorch `GradScaler` never raises `Attempting to unscale FP16 gradients`.
