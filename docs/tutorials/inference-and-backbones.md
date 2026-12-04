# Sliding-Window Inference & Backbones

## Multi-Boundary Sliding-Window Algorithm (`split()`)

Rather than running one forward pass per sentence, `NeuralSentenceSplitter.split(text)` processes long documents in fast sliding windows:

1. **Word-Safe Character Pre-Slicing**: Slices up to `max(char_buffer_size, max_length * 4)` characters at the last whitespace boundary so words are never split mid-token on buffer edges.
2. **Single Tokenization Pass**: Tokenizes the chunk once with `truncation=True` and `return_offsets_mapping=True`, detecting truncation via `last_valid_end < len(chunk.rstrip())` without double-tokenization or >512 warnings.
3. **Extract All Boundaries**: Collects **every** content token with $P(y_t = 1) \ge \text{threshold}$.
    - If the window was truncated and the very last truncated token before `[SEP]` was predicted as `1` alongside earlier boundaries, that right-edge split is deferred to the next window where it receives full right context.
4. **Carry Trailing Text Forward**: Slices all complete sentences directly from the original string via `offset_mapping[t][1]` and advances `remaining_text` to the leftover tail.
5. **2-Tier Anti-Loop Fallback**: If a truncated window has zero tokens above `threshold` (e.g., a pathological >512-token unpunctuated run-on), falls back to the highest-probability token if $\ge$ `min_fallback_threshold` (`0.15`), or backs off to the nearest whitespace boundary before the end of the window: guaranteeing finite termination without mid-word cuts.

---

## Why Positional Encoding Matters on Long Documents

Models with **learned absolute position embeddings** (`bert-base-cased`, `roberta-base`) only fine-tune position embeddings that appear frequently in training blocks. If training blocks have a median length of ~80 tokens, positions `350..511` remain largely unadapted and degrade when inferring on full 512-token windows.

In contrast, **`ModernBERT-base`** uses **RoPE (Rotary Position Embeddings)** plus alternating local (128-token) and global attention, making boundary detection invariant to absolute token position.

### Real Benchmark (`notebooks/compare_bert_vs_modernbert.ipynb`)

Evaluated on **10 unseen super-documents** (~706 tokens / 30 sentences each, built from `dataset/full/val.jsonl`) and a **10x stress test** (~1,442 tokens, 60 sentences):

| Model & Window | Real 706-tok Docs (`Exact F1`) | 10x Stress Test (`Exact F1`) |
| :--- | :---: | :---: |
| `bert-base-cased` (`max_length=512`) | `0.8282` | `0.6667` |
| `bert-base-cased` (`max_length=256`, calibrated) | `0.8945` | `0.9256` |
| **`ModernBERT-base` (`max_length=512`)** | **`0.9636`** | **`1.0000`** |
| **`ModernBERT-base` (`max_length=1024`)** | **`0.9652`** | **`1.0000`** |

!!! tip "Automatic Protection for Absolute-Position Models"
    Keep `max_length_percentile: 95.0` when training `bert-base-cased` or `roberta-base` so `fit()` automatically caps and saves a safe inference `max_length`. Set `max_length_percentile: null` for RoPE / relative-position models like `ModernBERT-base` and `DeBERTa-v3`.

---

## Single-File Binary Export & Model Cards

Calling `splitter.save_binary()` creates a versioned folder under `~/.nssp/models/{YYYY-mm-dd-HH-MM}_{backbone}/` containing:

- `weights.safetensors` (or a custom filename/format such as `splitter.save_binary("my_model.pt")`) with embedded metadata (`backbone`, `num_labels`, `threshold`, `max_length`, validation metrics).
- `MODEL_CARD.md` with dataset statistics, validation token/sentence F1 metrics, hyperparameters, and a usage snippet.

You can also pass a custom directory or full file path (for example `splitter.save_binary("custom_exports/run1")` or `splitter.save_binary("custom_exports/model.pt")`).

You can load either a specific run folder, a specific weights file, or automatically the latest model:

```python
from nssp import NeuralSentenceSplitter

# Auto-load latest from ~/.nssp/models
splitter = NeuralSentenceSplitter.from_latest_binary()

# Or load a specific run folder / custom directory / weights file
splitter = NeuralSentenceSplitter.from_binary(
    "~/.nssp/models/2026-11-28-23-45_answerdotai__ModernBERT-base"
)
```
