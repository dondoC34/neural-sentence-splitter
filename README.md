# Neural Sentence Splitter (`nssp`)

A cased Transformer-based framework for splitting arbitrarily long text into sentences using binary token classification, deterministic character-to-token alignment (`offset_mapping`), and multi-boundary sliding-window inference.

---

## Key Features

1. **Backbone-Agnostic Unified Model (`NeuralSentenceSplitter`)**:
   - Works with any Hugging Face cased Transformer compatible with `AutoModelForTokenClassification` and Fast Tokenizers (`use_fast=True`), including **`answerdotai/ModernBERT-base`** (RoPE, 8k native context — recommended for long documents), **`microsoft/deberta-v3-base`**, **`bert-base-cased`**, and **`roberta-base`**.
   - Binary token classification (`0` = non-boundary token, `1` = final token/subword of a sentence, `-100` = special/padding tokens) trained with dynamically weighted `CrossEntropyLoss` (`WeightedTokenClassificationTrainer`).
   - In-memory early stopping (`EarlyStoppingWindowCallback`) monitoring `eval_loss`, automatic validation threshold calibration, and optional `max_length` percentile calibration.
2. **Deterministic Character $\leftrightarrow$ Token Alignment (`offset_mapping`)**:
   - Labels are aligned strictly via character end offsets (`end_char`), so multi-subword words only label their final subword as `1`.
   - At inference time, input text is sliced directly on `offset_mapping[t][1]` without ever calling `tokenizer.decode()`, preserving 100% of original characters and punctuation.
3. **Multi-Boundary Sliding-Window Inference**:
   - Extracts **all** predicted boundaries (`P(y_t = 1) >= threshold`) per forward pass in a single tokenization step, carrying any trailing text forward to the next window when the input exceeds `max_length`, with word-safe anti-loop fallbacks.
4. **Simple JSONL Dataset Interface (`SentenceDataModule`)**:
   - Reads `.jsonl` files with one `{"sentences": [...]}` block per line.
   - Pass a single `.jsonl` file for an automatic 80/20 split, or a directory to auto-detect `val(idation)?.jsonl` vs training files.
   - Includes a ready-to-use sample dataset in `dataset/tiny/`.
5. **Pydantic + YAML Configuration & Versioned Single-File Export**:
   - All hyperparameters are validated by `TrainingConfig` (Pydantic) and optionally loaded from `configs/training_config.yml`.
   - Exports fine-tuned weights and metadata (`backbone`, `num_labels`, `threshold`, `max_length`) into a single binary file (`weights.safetensors`, `.pt`, or `.bin`) + auto-generated `MODEL_CARD.md` inside `~/.nssp/models/{YYYY-mm-dd-HH-MM}_{backbone}/` (overridable via `NSSP_HOME` or `--models-dir`).
   - Cache-first Hugging Face loading (`local_files_only=True` first, falling back to Hugging Face Hub).

---

## Quick Start

### 1. Inspect CLI commands and GPU diagnostics
```bash
uv run nssp --help
uv run nssp info
```

### 2. Fine-tune a model
```bash
# Minimal command (uses built-in TrainingConfig defaults)
uv run nssp train --data dataset/tiny --model answerdotai/ModernBERT-base

# Using the YAML configuration file (+ optional epoch override)
uv run nssp train --data dataset/tiny --model answerdotai/ModernBERT-base --config configs/training_config.yml --epochs 3
```

### 3. Split text from CLI
```bash
# Automatically loads the latest trained model from ~/.nssp/models
uv run nssp split --text "Dr. Eleanor Vance arrived at 8:30 a.m. yesterday. Everyone was ready! Did it work?"

# Or split a UTF-8 text file
uv run nssp split --file path/to/document.txt
```

### 4. Python API
```python
from src import NeuralSentenceSplitter

splitter = NeuralSentenceSplitter.from_latest_binary()
sentences = splitter.split(
    "Dr. Smith arrived at 9:30 a.m. yesterday. "
    "He tested the new neural sentence splitter in production!"
)
for idx, s in enumerate(sentences, start=1):
    print(f"[{idx}] {s}")
```

### 5. Run the test suite
```bash
uv run pytest
```
