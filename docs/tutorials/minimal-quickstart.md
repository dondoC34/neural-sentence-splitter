# Minimal Quickstart

This tutorial walks through fine-tuning a cased sentence splitter on the built-in `dataset/tiny` dataset (`150` training / `40` validation blocks) and running inference on new text.

!!! tip "Interactive Notebooks"
    Explore full interactive workflows in [`notebooks/demo_inference.ipynb`](https://github.com/dondoC34/neural-sentence-splitter/blob/main/notebooks/demo_inference.ipynb) and [`notebooks/compare_bert_vs_modernbert.ipynb`](https://github.com/dondoC34/neural-sentence-splitter/blob/main/notebooks/compare_bert_vs_modernbert.ipynb).

---

## Option A: Python API

### 1. Prepare Data and Fine-Tune

```python
from nssp import NeuralSentenceSplitter, SentenceDataModule, TrainingConfig

# Initialize any cased Hugging Face backbone with a Fast Tokenizer
splitter = NeuralSentenceSplitter(backbone="answerdotai/ModernBERT-base", max_length=512)

# Load & align dataset/tiny (auto-detects train.jsonl and val.jsonl)
data_module = SentenceDataModule(
    data_path="dataset/tiny",
    tokenizer=splitter.tokenizer,
    max_length=512,
    min_sentence_words=4,
)
train_ds, val_ds = data_module.prepare()

# Fine-tune with built-in defaults (or pass a YAML path)
config = TrainingConfig(num_train_epochs=3.0, max_length_percentile=None)
results = splitter.fit(train_ds, val_ds, training_config=config)

print("Calibrated threshold:", results["threshold"])
print("Validation metrics:", results["metrics"])
```

Behind the scenes, `splitter.fit(...)`:

1. Computes dynamic class weights `[1.0, sqrt(N_0 / N_1)]` on `train_ds`.
2. Trains with `WeightedTokenClassificationTrainer` (`fp32` loss, `EpochSummaryLoggingCallback`, and `EarlyStoppingWindowCallback` snapshotting best weights in RAM).
3. Grid-searches the optimal probability threshold `P(y=1)` on `val_ds` to maximize `f1_boundary`.
4. Evaluates end-to-end `exact_sentence_f1` using multi-boundary sliding-window inference across all validation blocks.

### 2. Save & Reload as a Single Binary

`splitter.save_binary()` automatically creates a versioned folder under `~/.nssp/models/{YYYY-mm-dd-HH-MM}_{backbone}/`, saves the single binary weights file, and writes `MODEL_CARD.md`:

```python
# Default: saves to ~/.nssp/models/{YYYY-mm-dd-HH-MM}_{backbone}/weights.safetensors + MODEL_CARD.md
saved_path = splitter.save_binary()

# Optional ways to customize filename, format, or target directory:
# splitter.save_binary("my_splitter")          # -> ~/.nssp/models/{ts}_{backbone}/my_splitter.safetensors
# splitter.save_binary("my_splitter.pt")       # -> ~/.nssp/models/{ts}_{backbone}/my_splitter.pt
# splitter.save_binary("custom_dir/exp1")      # -> custom_dir/exp1/weights.safetensors + MODEL_CARD.md
# splitter.save_binary("custom_dir/model.pt")  # -> custom_dir/model.pt + custom_dir/MODEL_CARD.md

# Later, from any working directory:
reloaded = NeuralSentenceSplitter.from_latest_binary()
sentences = reloaded.split(
    "Dr. Eleanor Vance arrived at 8:30 a.m. yesterday. "
    "She tested the new splitter on complex prose! Did it work?"
)
for i, s in enumerate(sentences, start=1):
    print(f"[{i}] {s}")
```

---

## Option B: CLI Equivalent

The exact same workflow takes two shell commands:

```bash
# 1. Fine-tune and export to ~/.nssp/models/{YYYY-mm-dd-HH-MM}_{model}/
uv run nssp train --data dataset/tiny --model answerdotai/ModernBERT-base --epochs 3

# 2. Split text using the latest saved model
uv run nssp split --text "Dr. Eleanor Vance arrived at 8:30 a.m. yesterday. Everyone was ready! Did it work?"
```
