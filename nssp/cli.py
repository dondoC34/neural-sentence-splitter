"""User-friendly Command-Line Interface (`nssp`) for training, splitting, and GPU diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from transformers.utils import logging as hf_logging

from nssp.config import (
    TrainingConfig,
    get_default_models_dir,
    get_nssp_home,
    is_native_bf16_supported,
)
from nssp.data.dataset import SentenceDataModule
from nssp.help_tables import (
    get_combined_help_tables,
    get_docs_help_table,
    get_split_help_table,
    get_train_help_table,
)
from nssp.modeling.serialization import build_model_run_dir, resolve_weights_filename
from nssp.modeling.splitter import NeuralSentenceSplitter

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Enable concise INFO logging for `nssp.*` while silencing noisy HTTP/HF third-party loggers."""
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%H:%M:%S"
        )
    )

    root = logging.getLogger()
    root.setLevel(logging.WARNING)

    app_logger = logging.getLogger("nssp")
    app_logger.setLevel(logging.INFO)
    app_logger.handlers.clear()
    app_logger.addHandler(handler)
    app_logger.propagate = False

    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    hf_logging.set_verbosity_error()


def print_cuda_info() -> None:
    """Print diagnostic information about `nssp` paths, PyTorch CUDA availability, and local GPUs."""
    print(f"NSSP Home: {get_nssp_home()}")
    print(f"Default Models Dir: {get_default_models_dir()}")
    available = torch.cuda.is_available()
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {available}")
    if available:
        print(f"CUDA Version (PyTorch): {torch.version.cuda}")
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            print(f"  [{idx}] {props.name} - Total Memory: {props.total_memory / (1024**2):.1f} MB")
            print(f"      Compute Capability: {props.major}.{props.minor}")
            print(f"      Native bf16 supported: {is_native_bf16_supported()}")


def run_training_pipeline(
    data_path: str | Path = "dataset/full",
    backbone: str = "bert-base-cased",
    models_dir: str | Path | None = None,
    training_config: TrainingConfig | str | Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
) -> dict[str, Any]:
    """Instantiate `NeuralSentenceSplitter`, prepare data, fine-tune, and export into a versioned run folder."""
    if isinstance(training_config, str | Path):
        cfg = TrainingConfig.from_yaml(training_config)
    elif training_config is None:
        cfg = TrainingConfig()
    else:
        cfg = training_config

    resolved_models_dir = Path(models_dir) if models_dir is not None else get_default_models_dir()

    splitter = NeuralSentenceSplitter(backbone=backbone, max_length=cfg.max_length)

    data_module = SentenceDataModule(
        data_path=data_path,
        tokenizer=splitter.tokenizer,
        max_length=cfg.max_length,
        min_sentence_words=cfg.min_sentence_words,
        val_split=cfg.val_split,
        seed=cfg.seed,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
    )
    train_dataset, val_dataset = data_module.prepare()

    fit_result = splitter.fit(train_dataset, val_dataset, training_config=cfg)
    metrics = fit_result["metrics"]

    run_dir = build_model_run_dir(resolved_models_dir, splitter.backbone)
    binary_path = run_dir / resolve_weights_filename(cfg.weights_format)

    if splitter._last_fit_summary is not None:
        splitter._last_fit_summary["training_args_summary"]["data_path"] = str(data_path)
        splitter._last_fit_summary["training_args_summary"]["min_sentence_words"] = (
            cfg.min_sentence_words
        )

    splitter.save_binary(path=binary_path, save_model_card=True)
    model_card_path = run_dir / "MODEL_CARD.md"

    return {
        "run_dir": run_dir,
        "binary_path": binary_path,
        "model_card_path": model_card_path,
        "metrics": metrics,
        "threshold": splitter.threshold,
        "max_length": splitter.max_length,
        "train_stats": train_dataset.stats,
        "val_stats": val_dataset.stats,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the simplified CLI argument parser for `nssp`."""
    parser = argparse.ArgumentParser(
        prog="nssp",
        description="Neural Sentence Splitter — Cased Transformer training and inference CLI.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Subcommand: train
    train_parser = subparsers.add_parser("train", help="Fine-tune a sentence splitter model")
    train_parser.add_argument(
        "--data", type=str, required=True, help="Path to .jsonl file or directory (required)"
    )
    train_parser.add_argument(
        "--model", type=str, default="bert-base-cased", help="HuggingFace backbone ID or local path"
    )
    train_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML training config path (defaults to built-in TrainingConfig)",
    )
    train_parser.add_argument(
        "--epochs", type=float, default=None, help="Optional override for training epochs"
    )
    train_parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="Output root directory for saved models (defaults to ~/.nssp/models, overridable via NSSP_HOME)",
    )

    # Subcommand: split
    split_parser = subparsers.add_parser("split", help="Split raw text or a file into sentences")
    text_group = split_parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text", type=str, help="Input text string to split")
    text_group.add_argument("--file", type=str, help="Path to UTF-8 text file to split")
    split_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to run folder or weights file (default: latest)",
    )
    split_parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="Directory searched when --model is omitted (defaults to ~/.nssp/models, overridable via NSSP_HOME)",
    )
    split_parser.add_argument(
        "--threshold", type=float, default=None, help="Optional probability threshold override"
    )

    # Subcommand: docs
    docs_parser = subparsers.add_parser(
        "docs", help="Serve local MkDocs documentation and open in browser"
    )
    docs_subparsers = docs_parser.add_subparsers(dest="docs_subcommand")
    docs_start_parser = docs_subparsers.add_parser(
        "start",
        aliases=["serve"],
        help="Start local MkDocs development server and open the browser",
    )
    docs_start_parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host IP address to bind the docs server to (default: 127.0.0.1)",
    )
    docs_start_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port number to serve documentation on (default: 8000)",
    )
    docs_start_parser.add_argument(
        "--no-open",
        action="store_true",
        default=False,
        help="Do not automatically open the documentation URL in a web browser",
    )

    # Subcommand: info
    subparsers.add_parser("info", help="Print PyTorch / CUDA GPU diagnostic information")

    return parser


def start_docs_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> int:
    """Start the local MkDocs live-reload development server and optionally open the browser."""
    if importlib.util.find_spec("mkdocs") is None:
        logger.error(
            "MkDocs is not installed. Install docs dependencies with: uv sync --group docs"
        )
        return 1

    config_file = Path("mkdocs.yml")
    if not config_file.is_file():
        config_file = Path(__file__).resolve().parent.parent / "mkdocs.yml"
    if not config_file.is_file():
        logger.error("Could not locate 'mkdocs.yml' in current directory or repository root.")
        return 1

    dev_addr = f"{host}:{port}"
    cmd = [
        sys.executable,
        "-m",
        "mkdocs",
        "serve",
        "-a",
        dev_addr,
        "-f",
        str(config_file),
    ]
    if open_browser:
        cmd.append("--open")

    url = f"http://{dev_addr}"
    logger.info("Starting nssp documentation server at %s ...", url)
    print(f"\n[nssp] Documentation running at: {url}")
    print("[nssp] Press Ctrl+C to terminate the server.\n")
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        logger.info("Documentation server stopped by user.")
        return 0


def run_docs(args: argparse.Namespace) -> int:
    """Dispatch `nssp docs` subcommands."""
    if getattr(args, "docs_subcommand", None) in ("start", "serve"):
        return start_docs_server(
            host=args.host,
            port=args.port,
            open_browser=not args.no_open,
        )
    print(get_docs_help_table())
    return 0


def main() -> None:
    """CLI entrypoint for `nssp`."""
    args_list = sys.argv[1:]
    is_help = any(arg in ("-h", "--help", "help") for arg in args_list)

    if is_help:
        if "train" in args_list:
            print(get_train_help_table())
        elif "split" in args_list:
            print(get_split_help_table())
        elif "docs" in args_list:
            print(get_docs_help_table())
        else:
            print(get_combined_help_tables())
        sys.exit(0)

    if not args_list:
        print(get_combined_help_tables())
        sys.exit(0)

    _configure_logging()
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        overrides: dict[str, Any] = {}
        if args.epochs is not None:
            overrides["num_train_epochs"] = args.epochs

        if args.config:
            logger.info(
                "Loading training config from '%s' (model='%s')...", args.config, args.model
            )
            train_cfg = TrainingConfig.from_yaml(args.config, **overrides)
        else:
            logger.info("Using built-in TrainingConfig defaults (model='%s')...", args.model)
            train_cfg = TrainingConfig.from_dict(overrides)

        result = run_training_pipeline(
            data_path=args.data,
            backbone=args.model,
            models_dir=args.models_dir,
            training_config=train_cfg,
        )
        logger.info(
            "Pipeline completed | binary=%s | model_card=%s | threshold=%.2f | max_length=%d",
            result["binary_path"],
            result["model_card_path"],
            result["threshold"],
            result["max_length"],
        )

    elif args.command == "split":
        if args.model:
            splitter = NeuralSentenceSplitter.from_binary(args.model)
        else:
            splitter = NeuralSentenceSplitter.from_latest_binary(args.models_dir)
        if args.threshold is not None:
            splitter.threshold = args.threshold

        input_text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
        for idx, sent in enumerate(splitter.split(input_text), 1):
            print(f"[{idx}] {sent}")

    elif args.command == "docs":
        sys.exit(run_docs(args))

    elif args.command == "info":
        print_cuda_info()

    else:
        print(get_combined_help_tables())


if __name__ == "__main__":
    main()
