# CLI Reference (`nssp`)

The `nssp` command-line interface provides four focused subcommands: `train`, `split`, `docs`, and `info`. Run `nssp --help` or `nssp <command> --help` at any time to display formatted parameter tables.

---

## `nssp train`

Fine-tunes a cased Transformer backbone on a `.jsonl` dataset, calibrates `threshold` (and optionally `max_length`), exports `weights.<ext>` + `MODEL_CARD.md` into a versioned run directory.

```bash
uv run nssp train --data <PATH> [OPTIONS]
```

| Parameter | Type / Default | Description |
| :--- | :--- | :--- |
| `--data` | `path` (**required**) | Path to a `.jsonl` file (80/20 split) or directory (auto-detects `val(idation)?.jsonl`). |
| `--model` | `str` (`bert-base-cased`) | Hugging Face cased backbone ID or local model directory. |
| `--config` | `path` (`None` / built-in) | Optional YAML config path (e.g. `configs/training_config.yml`). If omitted, uses `TrainingConfig` defaults. |
| `--epochs` | `float` (from config) | Optional quick override for number of training epochs. |
| `--models-dir` | `path` (`~/.nssp/models`) | Root folder for saved runs (respects `NSSP_HOME`). |

---

## `nssp split`

Splits a raw string or a UTF-8 text file into sentences using a trained single-file model.

```bash
uv run nssp split (--text "<TEXT>" | --file <PATH>) [OPTIONS]
```

| Parameter | Type / Default | Description |
| :--- | :--- | :--- |
| `--text` | `str` (excl. `--file`) | Raw input text string to split. |
| `--file` | `path` (excl. `--text`) | Path to a UTF-8 text file to split. |
| `--model` | `path` (auto-latest) | Path to a run folder or `weights.<ext>` file. Defaults to latest in `--models-dir`. |
| `--models-dir` | `path` (`~/.nssp/models`) | Directory searched when `--model` is omitted (respects `NSSP_HOME`). |
| `--threshold` | `float` (from model) | Optional override for boundary probability threshold $P(y=1) \ge \tau$. |

---

## `nssp docs`

Serves this MkDocs documentation locally with live reload.

```bash
uv run nssp docs start [--host 127.0.0.1] [--port 8000] [--no-open]
```

*(Requires docs dependencies installed via `uv sync --group docs`.)*

---

## `nssp info`

Displays `NSSP_HOME`, default models directory, PyTorch/CUDA version, GPU VRAM, compute capability, and native hardware `bf16` support.

```bash
uv run nssp info
```
