# Neural Sentence Splitter (`nssp`)

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-teal?logo=materialformkdocs&logoColor=white)](https://dondoc34.github.io/neural-sentence-splitter/)
[![CI](https://github.com/dondoC34/neural-sentence-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/dondoC34/neural-sentence-splitter/actions/workflows/ci.yml)
[![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Transformers%20%26%20Safetensors-orange)](https://huggingface.co/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063.svg)](https://docs.pydantic.dev/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

> **Full Documentation (Tutorials, Configuration, CLI & API Reference):** [https://dondoc34.github.io/neural-sentence-splitter/](https://dondoc34.github.io/neural-sentence-splitter/)

**Neural Sentence Splitter (`nssp`)** is a lightweight, backbone-agnostic framework for fine-tuning and running inference with cased Transformer models on sentence boundary detection.

It frames sentence splitting as binary token classification with deterministic `offset_mapping` character slicing and multi-boundary sliding-window inference, enabling lossless segmentation of arbitrarily long documents.

---

## Key Features

- **Backbone-Agnostic Token Classification**: Works with any cased Hugging Face Transformer supporting `AutoModelForTokenClassification` and Fast Tokenizers (e.g., `answerdotai/ModernBERT-base`, `microsoft/deberta-v3-base`, `bert-base-cased`, `roberta-base`).
- **Lossless Character Slicing (`offset_mapping`)**: Aligns training labels and inference cuts strictly on character offsets without calling `tokenizer.decode()`, preserving 100% of original whitespace and punctuation.
- **Multi-Boundary Sliding Window**: Extracts all predicted sentence boundaries per forward pass and advances across documents of any length with word-safe anti-loop fallbacks.
- **Imbalance-Aware Training & Auto-Calibration**: Uses dynamically weighted `CrossEntropyLoss`, in-memory early stopping (`EarlyStoppingWindowCallback`), validation threshold calibration, and optional `max_length` percentile calibration.
- **Single-File Binary Export & Model Cards**: Saves weights and metadata (`backbone`, `threshold`, `max_length`) as a single `.safetensors`, `.pt`, or `.bin` file alongside an auto-generated `MODEL_CARD.md` under `~/.nssp/models/` (overridable via `NSSP_HOME`).
- **Pydantic v2 Configuration & CLI**: Validated `TrainingConfig` with built-in defaults, optional YAML overrides, and a clean `nssp` CLI (`train`, `split`, `info`, `docs`).

---

## Installation

**Prerequisites**: Python `>= 3.11, < 3.13` and [`uv`](https://docs.astral.sh/uv/) (recommended).

```bash
git clone https://github.com/dondoC34/neural-sentence-splitter.git
cd neural-sentence-splitter

# Install dependencies and create the virtual environment
uv sync

# Verify CLI installation and GPU/CUDA availability
uv run nssp info
```

Alternatively, install with standard `pip`:

```bash
pip install -e .
```

---

## Quick Start

### Command Line Interface (`nssp`)

```bash
# Inspect all CLI commands
uv run nssp --help

# Fine-tune on the included sample dataset (uses built-in defaults)
uv run nssp train --data dataset/tiny --model answerdotai/ModernBERT-base

# Fine-tune with a YAML config and custom epoch count
uv run nssp train --data dataset/tiny --model answerdotai/ModernBERT-base --config configs/training_config.yml --epochs 3

# Split text using the latest saved model in ~/.nssp/models
uv run nssp split --text "Dr. Eleanor Vance arrived at 8:30 a.m. yesterday. Everyone was ready! Did it work?"

# Or split a UTF-8 file
uv run nssp split --file path/to/document.txt
```

### Python API

```python
from nssp import NeuralSentenceSplitter, SentenceDataModule, TrainingConfig

# 1. Initialize the splitter and prepare train/val splits from JSONL
splitter = NeuralSentenceSplitter(backbone="answerdotai/ModernBERT-base")
dm = SentenceDataModule(data_path="dataset/tiny", tokenizer=splitter.tokenizer)
train_ds, val_ds = dm.prepare()

# 2. Fine-tune and save a single-file binary + MODEL_CARD.md to ~/.nssp/models/
splitter.fit(train_ds, val_ds, training_config=TrainingConfig(num_train_epochs=3))
splitter.save_binary("modernbert_splitter")

# 3. Load the latest saved model and split text
splitter = NeuralSentenceSplitter.from_latest_binary()
sentences = splitter.split(
    "Dr. Smith arrived at 9:30 a.m. yesterday. "
    "He tested the new neural sentence splitter in production!"
)
for idx, sentence in enumerate(sentences, start=1):
    print(f"[{idx}] {sentence}")
```

Interactive notebooks are available in [`notebooks/demo_inference.ipynb`](notebooks/demo_inference.ipynb) and [`notebooks/compare_bert_vs_modernbert.ipynb`](notebooks/compare_bert_vs_modernbert.ipynb).

---

## Dataset Format

`SentenceDataModule` reads `.jsonl` files where each line is a JSON object containing a `"sentences"` list:

```json
{"sentences": ["Dr. Smith arrived at 9:30 a.m. yesterday.", "He opened the lab immediately."]}
{"sentences": ["Did it work?", "Yes, every sentence was preserved verbatim!"]}
```

A ready-to-use sample dataset is included in [`dataset/tiny/`](dataset/tiny/). See the [Dataset Format documentation](https://dondoc34.github.io/neural-sentence-splitter/getting-started/dataset-format/) for directory auto-detection and splitting rules.

---

## Repository Structure

```text
neural-sentence-splitter/
├── configs/training_config.yml   # Optional YAML template for TrainingConfig
├── dataset/tiny/                 # Sample JSONL dataset for quick tests
├── docs/                         # MkDocs Material documentation source
├── notebooks/                    # End-to-end training and inference notebooks
├── nssp/
│   ├── cli.py                    # `nssp` CLI entrypoint (train, split, info, docs)
│   ├── config.py                 # Pydantic v2 TrainingConfig and NSSP_HOME helpers
│   ├── data/                     # SentenceDataModule and offset-aligned TokenDataset
│   └── modeling/                 # NeuralSentenceSplitter, weighted trainer, metrics, model cards
├── tests/                        # Pytest unit test suite
├── mkdocs.yml                    # MkDocs Material & mkdocstrings configuration
└── pyproject.toml                # Package metadata, dependencies, Ruff/Mypy settings
```

---

## Documentation & Development

Browse the full documentation online at **[dondoc34.github.io/neural-sentence-splitter](https://dondoc34.github.io/neural-sentence-splitter/)**, or serve it locally:

```bash
uv sync --group docs
uv run nssp docs start
```

Run tests, linting, and type-checking locally:

```bash
uv sync --dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy nssp
```
