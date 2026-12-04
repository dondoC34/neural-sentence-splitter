"""Formatted ASCII help tables for the `nssp` CLI (100% compatible across OS / terminals)."""

from __future__ import annotations

import textwrap

TRAIN_OPTIONS: list[tuple[str, str, str]] = [
    (
        "--data",
        "path (required)",
        "Path to a .jsonl file (auto 80/20 split) or directory (auto-detects val(idation)?.jsonl).",
    ),
    (
        "--model",
        "str (default: 'bert-base-cased')",
        "Hugging Face cased backbone ID or local model directory.",
    ),
    (
        "--config",
        "path (default: None / built-in)",
        "Optional YAML training config path. If omitted, uses TrainingConfig Pydantic defaults.",
    ),
    (
        "--epochs",
        "float (default: from config)",
        "Optional quick override for total training epochs.",
    ),
    (
        "--models-dir",
        "path (default: '~/.nssp/models')",
        "Root folder for saved runs `{YYYY-mm-dd-HH-MM}_{model}/weights.<ext>` (respects NSSP_HOME).",
    ),
]

SPLIT_OPTIONS: list[tuple[str, str, str]] = [
    (
        "--text",
        "str (mutually excl. --file)",
        "Raw input text string to split into sentences.",
    ),
    (
        "--file",
        "path (mutually excl. --text)",
        "Path to a UTF-8 text file to split into sentences.",
    ),
    (
        "--model",
        "path (default: auto-latest)",
        "Path to a model run folder or weights.<ext> file. If omitted, picks latest in --models-dir.",
    ),
    (
        "--models-dir",
        "path (default: '~/.nssp/models')",
        "Directory searched for the latest model when --model is omitted (respects NSSP_HOME).",
    ),
    (
        "--threshold",
        "float (default: from model)",
        "Optional override for boundary probability threshold P(y=1) >= threshold.",
    ),
]

MODEL_EXAMPLES: list[tuple[str, str, str]] = [
    (
        "answerdotai/ModernBERT-base",
        "~149M | RoPE",
        "Recommended: cased, 8k native context, no absolute position decay on long texts.",
    ),
    (
        "microsoft/deberta-v3-base",
        "~184M | RelPos",
        "Strong bidirectional encoder with disentangled relative position bias (cased).",
    ),
    (
        "bert-base-cased",
        "~110M | AbsPos",
        "Fast classic baseline; benefits from max_length_percentile calibration on long texts.",
    ),
    (
        "roberta-base",
        "~125M | AbsPos",
        "Cased BPE encoder, strong English baseline (512 token context).",
    ),
]

DOCS_COMMANDS: list[tuple[str, str, str]] = [
    (
        "start (serve)",
        "nssp docs start [OPTIONS]",
        "Start local MkDocs live-reload server and open browser (--host, --port, --no-open).",
    ),
]


def render_table(
    title: str,
    subtitle: str,
    rows: list[tuple[str, str, str]],
    headers: tuple[str, str, str] = ("Parameter", "Type / Default", "Description"),
    w_param: int = 18,
    w_type: int = 30,
    w_desc: int = 52,
) -> str:
    """Render a clean ASCII table for CLI parameter documentation."""
    h_sep = f"+{'-' * (w_param + 2)}+{'-' * (w_type + 2)}+{'-' * (w_desc + 2)}+"
    header_line = f"| {headers[0]:<{w_param}} | {headers[1]:<{w_type}} | {headers[2]:<{w_desc}} |"

    lines: list[str] = [
        "",
        f"=== {title.upper()} ===",
        subtitle,
        "",
        h_sep,
        header_line,
        h_sep,
    ]

    for i, (param, ptype, desc) in enumerate(rows):
        p_wrap = textwrap.wrap(param, width=w_param) or [""]
        t_wrap = textwrap.wrap(ptype, width=w_type) or [""]
        d_wrap = textwrap.wrap(desc, width=w_desc) or [""]

        for idx in range(max(len(p_wrap), len(t_wrap), len(d_wrap))):
            p_chunk = p_wrap[idx] if idx < len(p_wrap) else ""
            t_chunk = t_wrap[idx] if idx < len(t_wrap) else ""
            d_chunk = d_wrap[idx] if idx < len(d_wrap) else ""
            lines.append(f"| {p_chunk:<{w_param}} | {t_chunk:<{w_type}} | {d_chunk:<{w_desc}} |")

        if i < len(rows) - 1:
            lines.append(h_sep)

    lines.append(h_sep)
    lines.append("")
    return "\n".join(lines)


def get_model_examples_table() -> str:
    """Generate the formatted table of recommended cased Transformer backbones."""
    return render_table(
        title="RECOMMENDED BACKBONE MODELS (HUGGING FACE IDS)",
        subtitle="Cased encoders with Fast Tokenizers compatible with `nssp train --model <id>`:",
        rows=MODEL_EXAMPLES,
        headers=("Model ID (Hugging Face)", "Size / PosEnc", "Notes"),
        w_param=28,
        w_type=16,
        w_desc=56,
    )


def get_train_help_table() -> str:
    """Generate the formatted help table for `nssp train`."""
    table = render_table(
        title="COMMAND: nssp train",
        subtitle=(
            "Fine-tunes a cased Transformer for sentence boundary detection.\n"
            "Customize lr, batch size, precision, calibration, and early stopping in `configs/training_config.yml`."
        ),
        rows=TRAIN_OPTIONS,
    )
    return table + "\n" + get_model_examples_table()


def get_split_help_table() -> str:
    """Generate the formatted help table for `nssp split`."""
    return render_table(
        title="COMMAND: nssp split",
        subtitle="Splits raw text or a UTF-8 file into sentences using a trained single-file model.",
        rows=SPLIT_OPTIONS,
    )


def get_docs_help_table() -> str:
    """Generate the formatted help table for `nssp docs`."""
    return render_table(
        title="COMMAND: nssp docs",
        subtitle="Preview the MkDocs documentation locally with live reload.",
        rows=DOCS_COMMANDS,
        headers=("Subcommand", "Syntax", "Description"),
        w_param=16,
        w_type=30,
        w_desc=54,
    )


def get_combined_help_tables() -> str:
    """Generate the full CLI reference banner and tables for `nssp --help`."""
    banner = [
        "==========================================================================================================",
        "                                      nssp CLI - PARAMETER REFERENCE                                      ",
        "==========================================================================================================",
        "Usage:",
        "  nssp train [OPTIONS]    Fine-tune a cased Transformer using built-in defaults or a YAML config",
        "  nssp split [OPTIONS]    Split text or a file using a trained model (auto-loads latest if omitted)",
        "  nssp docs [COMMAND]     Serve MkDocs documentation locally and open in browser",
        "  nssp info               Display CUDA / GPU hardware diagnostic information",
        "",
        "Run 'nssp <command> --help' to inspect an individual command.",
    ]
    return (
        "\n".join(banner)
        + "\n"
        + get_train_help_table()
        + "\n"
        + get_split_help_table()
        + "\n"
        + get_docs_help_table()
    )
