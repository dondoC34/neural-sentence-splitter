"""Automatic Model Card generator creating a comprehensive Markdown report at the end of training."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.dataset import DatasetStats


def _format_stats_row(stats: DatasetStats) -> str:
    """Format a DatasetStats instance as a Markdown table row."""
    return (
        f"| **{stats.split_name}** | {stats.num_files:,} | {stats.num_blocks:,} | "
        f"{stats.num_sentences:,} | {stats.num_filtered_short_sentences:,} | "
        f"{stats.total_valid_tokens:,} | {stats.num_label_zero:,} | {stats.num_label_one:,} "
        f"({stats.positive_ratio * 100:.2f}%) |"
    )


def generate_model_card(
    output_path: str | Path,
    backbone: str,
    binary_path: str | Path,
    train_stats: DatasetStats,
    val_stats: DatasetStats | None = None,
    metrics: dict[str, float] | None = None,
    training_args_summary: dict[str, Any] | None = None,
) -> str:
    """Generate and write a detailed Markdown Model Card summarizing dataset, architecture, and metrics."""
    card_file = Path(output_path)
    card_file.parent.mkdir(parents=True, exist_ok=True)
    bin_file = Path(binary_path)
    size_mb = (bin_file.stat().st_size / (1024 * 1024)) if bin_file.exists() else 0.0

    metrics = metrics or {}
    training_args_summary = training_args_summary or {}
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    stats_rows = [_format_stats_row(train_stats)]
    if val_stats is not None:
        stats_rows.append(_format_stats_row(val_stats))
    stats_table = "\n".join(stats_rows)

    metric_lines = []
    for k, v in metrics.items():
        if isinstance(v, float):
            metric_lines.append(f"| `{k}` | **{v:.4f}** |")
        else:
            metric_lines.append(f"| `{k}` | **{v}** |")
    metrics_table = "\n".join(metric_lines) if metric_lines else "| N/A | N/A |"

    hyperparam_lines = [f"- **{k}**: `{v}`" for k, v in training_args_summary.items()]
    hyperparams_md = "\n".join(hyperparam_lines) if hyperparam_lines else "- Default configuration"

    markdown = f"""# Neural Sentence Splitter — Model Card

> **Generated**: {timestamp}  
> **Backbone Architecture**: `{backbone}` (`AutoModelForTokenClassification`, Cased, `num_labels=2`)  
> **Single Binary Artifact**: `{bin_file.name}` ({size_mb:.2f} MB)

---

## 1. Model Overview
This model splits arbitrarily long text into sentences using binary token classification over a cased Transformer backbone.

- **Task Formulation**: Binary Token Classification (`0` = non-boundary token, `1` = final token of a sentence, `-100` = special/padding tokens `[CLS]`, `[SEP]`, `[PAD]`).
- **Character-to-Token Mapping**: Deterministic alignment via Fast Tokenizer `return_offsets_mapping=True`. During inference, the input text is sliced directly at `offset_mapping[t][1]` (`end_char`) of the **first** token predicted as `1`, preserving 100% of original characters without calling `tokenizer.decode()`.
- **Single-File Binary Serialization**: Only the fine-tuned `state_dict` and lightweight metadata (`backbone`, `num_labels`, `threshold`) are stored in `{bin_file.name}` (tracked via Git LFS).

---

## 2. Dataset Statistics (JSONL)

| Split | Files | Packed Blocks | Sentences | Filtered Short Sentences | Valid Tokens | Label `0` Tokens | Label `1` Boundary Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{stats_table}

---

## 3. Evaluation Performance (Validation)

| Metric | Score |
| :--- | :---: |
{metrics_table}

---

## 4. Training Hyperparameters & Class Weighting
{hyperparams_md}

---

## 5. Usage Example

```python
from src import NeuralSentenceSplitter

splitter = NeuralSentenceSplitter.from_latest_binary()
sentences = splitter.split("Dr. Smith arrived at 5:30 p.m. Everyone had a great time!")
for idx, s in enumerate(sentences, 1):
    print(f"[{{idx}}] {{s}}")
```
"""

    card_file.write_text(markdown, encoding="utf-8")
    return markdown
