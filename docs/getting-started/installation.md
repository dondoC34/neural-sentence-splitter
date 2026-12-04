# Installation & Storage

## Requirements

- **Python**: `>= 3.11, < 3.13`
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- **Hardware**: NVIDIA GPU with 8 GB+ VRAM recommended for fine-tuning (CPU is fully supported for inference and small experiments)

---

## Installing with `uv`

Clone the repository and synchronize dependencies:

```bash
git clone https://github.com/dondoC34/neural-sentence-splitter.git
cd neural-sentence-splitter

# Core + dev dependencies (automatically pulls CUDA 12.6 PyTorch on Windows/Linux)
uv sync --extra dev

# Optional: install documentation dependencies (MkDocs Material + mkdocstrings)
uv sync --extra dev --group docs
```

Verify the installation and GPU detection:

```bash
uv run nssp info
```

Example output on an NVIDIA RTX 2070 Super:

```text
NSSP Home: C:\Users\utente\.nssp
Default Models Dir: C:\Users\utente\.nssp\models
PyTorch: 2.14.1+cu126
CUDA Available: True
CUDA Version (PyTorch): 12.6
  [0] NVIDIA GeForce RTX 2070 Super with Max-Q Design - Total Memory: 8191.7 MB
      Compute Capability: 7.5
      Native bf16 supported: False
```

---

## Storage Layout (`~/.nssp/` and `NSSP_HOME`)

To ensure the CLI and Python library work from **any working directory** once installed, `nssp` stores trained artifacts under `~/.nssp/` by default:

```text
~/.nssp/
├── models/
│   ├── 2026-11-27-17-29_bert-base-cased/
│   │   ├── MODEL_CARD.md
│   │   └── weights.safetensors
│   └── 2026-11-28-23-45_answerdotai__ModernBERT-base/
│       ├── MODEL_CARD.md
│       └── weights.safetensors
└── checkpoints/            # Used only if early stopping is disabled
```

You can relocate this root directory globally via the `NSSP_HOME` environment variable:

```bash
# Linux / macOS
export NSSP_HOME=/mnt/storage/nssp

# PowerShell (Windows)
$env:NSSP_HOME = "D:\nssp_home"
```

Or override the models directory per command via `--models-dir /path/to/models`.

---

## Cache-First Hugging Face Loading

Base backbones (`AutoConfig`, `AutoTokenizer`, `AutoModelForTokenClassification`) are loaded via `load_pretrained_cache_first`:

1. Attempts `local_files_only=True` first using the standard Hugging Face cache (`~/.cache/huggingface/hub/`, overridable via `HF_HOME` / `HF_HUB_CACHE`): **zero network latency** when already cached.
2. If not present locally, falls back to downloading from Hugging Face Hub.
3. If both fail (e.g., offline without cache), raises a descriptive `RuntimeError` explaining how to enable internet access, pass a local directory as `backbone`, or populate the Hugging Face cache.

!!! tip "Inference Never Downloads Base Weights"
    `NeuralSentenceSplitter.from_binary()` instantiates the model skeleton from `AutoConfig` + `from_config` and loads your fine-tuned weights directly from `weights.safetensors`. Only the lightweight config and tokenizer JSON files (~600 KB) are read from the Hugging Face cache.
