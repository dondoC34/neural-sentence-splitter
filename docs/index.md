# Neural Sentence Splitter (`nssp`)

**Neural Sentence Splitter (`nssp`)** is a lightweight, backbone-agnostic framework for splitting arbitrarily long text into sentences using **cased Transformer encoders** (such as `ModernBERT-base`, `DeBERTa-v3`, `bert-base-cased`, and `roberta-base`) formulated as **binary token classification**.

Designed for accuracy on real-world prose (abbreviations, decimals, URLs, nested quotes, and noisy text without spaces after punctuation) and developer ergonomics, `nssp` runs comfortably on **8 GB VRAM** consumer GPUs with configurable mixed precision (`fp16` / `bf16` / `fp32`), **In-Memory Early Stopping**, automatic **threshold & `max_length` calibration**, and **single-file binary export**.

---

## Architecture Overview

```mermaid
flowchart LR
    Data[".jsonl Dataset<br/>({sentences: [...]})"] --> DM["SentenceDataModule<br/>(offset_mapping alignment)"]
    Cfg["TrainingConfig<br/>(Pydantic v2 / YAML)"] --> Model["NeuralSentenceSplitter<br/>(ModernBERT / DeBERTa / BERT)"]
    DM --> Model
    Model --> Fit["fit()<br/>Weighted CE + EarlyStopping<br/>+ Threshold & MaxLen Calibration"]
    Fit --> Bin["Versioned Run Folder<br/>(~/.nssp/models/{ts}_{model}/<br/>weights.safetensors + MODEL_CARD.md)"]
    Bin --> Split["from_latest_binary() /<br/>nssp split<br/>(Multi-Boundary Sliding Window)"]
```

---

## Core Design Principles

1. **Backbone-Agnostic Token Classification (`0`, `1`, `-100`)**:
    - Supports any Hugging Face cased Transformer compatible with `AutoModelForTokenClassification` and a Fast Tokenizer (`use_fast=True`).
    - Uses `WeightedTokenClassificationTrainer` with dynamically computed class weights (`[1.0, sqrt(N_0 / N_1)]`) to counter the ~95%/5% class imbalance.
2. **Deterministic Character $\leftrightarrow$ Token Alignment (`offset_mapping`)**:
    - Sentence end indices (`end_char`) map deterministically to the **final token or subword** of each sentence.
    - At inference time, the raw input string is sliced directly via `offset_mapping[t][1]` without ever calling `tokenizer.decode()`, preserving 100% of original characters, casing, and spacing.
3. **Multi-Boundary Sliding-Window Inference**:
    - Extracts **all** predicted boundaries per forward pass in a single tokenization step, carrying any trailing text forward when input exceeds `max_length`, with word-safe anti-loop fallbacks.
4. **Single Source of Truth with Pydantic v2**:
    - `TrainingConfig` validates every parameter (`extra="forbid"`, `validate_assignment=True`) and provides built-in defaults: no external YAML file is required.
5. **CWD-Independent Storage (`~/.nssp/`) & Cache-First Loading**:
    - Trained models default to `~/.nssp/models/{YYYY-mm-dd-HH-MM}_{backbone}/` (overridable via `NSSP_HOME` or `--models-dir`).
    - Hugging Face artifacts are loaded **cache-first** (`local_files_only=True` before hitting the Hub), enabling fast offline startup.

---

## Where to Go Next

- **[Installation & Storage](getting-started/installation.md)**: Install with `uv`, verify CUDA GPU support, and configure `NSSP_HOME`.
- **[Dataset Format](getting-started/dataset-format.md)**: Prepare custom `.jsonl` datasets and understand `offset_mapping` subword alignment.
- **[Minimal Quickstart](tutorials/minimal-quickstart.md)**: Fine-tune and split text in under 15 lines of Python or two CLI commands.
- **[Customized Fine-Tuning](tutorials/custom-fine-tuning.md)**: Tune `configs/training_config.yml`, precision, early stopping, and calibration.
- **[Sliding-Window Inference & Backbones](tutorials/inference-and-backbones.md)**: Understand why RoPE (`ModernBERT-base`) outperforms BERT's absolute position embeddings on long documents.
- **[API Reference](api/splitter.md)**: Full class and function documentation generated directly from source.
