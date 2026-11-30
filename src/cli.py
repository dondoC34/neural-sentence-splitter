"""User-friendly Command-Line Interface (`nssp`) for training, splitting, and GPU diagnostics."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from transformers.utils import logging as hf_logging

from src.config import (
    TrainingConfig,
    get_default_models_dir,
    get_nssp_home,
    is_native_bf16_supported,
)
from src.data.dataset import SentenceDataModule
from src.help_tables import (
    get_combined_help_tables,
    get_split_help_table,
    get_train_help_table,
)
from src.modeling.model_card import generate_model_card
from src.modeling.serialization import build_model_run_dir, resolve_weights_filename
from src.modeling.splitter import NeuralSentenceSplitter

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Enable concise INFO logging for `src.*` while silencing noisy HTTP/HF third-party loggers."""
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%H:%M:%S")
    )

    root = logging.getLogger()
    root.setLevel(logging.WARNING)

    app_logger = logging.getLogger("src")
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

    splitter.save_binary(
        path=binary_path,
        extra_metadata={
            "f1_boundary": f"{metrics.get('f1_boundary', 0.0):.4f}",
            "exact_sentence_f1": f"{metrics.get('exact_sentence_f1', 0.0):.4f}",
        },
    )

    model_card_path = run_dir / "MODEL_CARD.md"
    generate_model_card(
        output_path=model_card_path,
        backbone=splitter.backbone,
        binary_path=binary_path,
        train_stats=train_dataset.stats,
        val_stats=val_dataset.stats,
        metrics=metrics,
        training_args_summary={
            "data_path": str(data_path),
            "backbone": splitter.backbone,
            "max_length": splitter.max_length,
            "min_sentence_words": cfg.min_sentence_words,
            "precision": cfg.precision,
            "num_train_epochs": cfg.num_train_epochs,
            "batch_size": cfg.per_device_train_batch_size,
            "learning_rate": cfg.learning_rate,
            "early_stopping_metric": cfg.early_stopping_metric,
            "early_stopping_window": cfg.early_stopping_window,
            "class_weights": fit_result["class_weights"],
            "inference_threshold": splitter.threshold,
        },
    )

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
    train_parser.add_argument("--data", type=str, required=True, help="Path to .jsonl file or directory (required)")
    train_parser.add_argument("--model", type=str, default="bert-base-cased", help="HuggingFace backbone ID or local path")
    train_parser.add_argument("--config", type=str, default=None, help="Optional YAML training config path (defaults to built-in TrainingConfig)")
    train_parser.add_argument("--epochs", type=float, default=None, help="Optional override for training epochs")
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
    split_parser.add_argument("--model", type=str, default=None, help="Path to run folder or weights file (default: latest)")
    split_parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="Directory searched when --model is omitted (defaults to ~/.nssp/models, overridable via NSSP_HOME)",
    )
    split_parser.add_argument("--threshold", type=float, default=None, help="Optional probability threshold override")

    # Subcommand: info
    subparsers.add_parser("info", help="Print PyTorch / CUDA GPU diagnostic information")

    return parser


def main() -> None:
    """CLI entrypoint for `nssp`."""
    args_list = sys.argv[1:]
    is_help = any(arg in ("-h", "--help", "help") for arg in args_list)

    if is_help:
        if "train" in args_list:
            print(get_train_help_table())
        elif "split" in args_list:
            print(get_split_help_table())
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
            logger.info("Loading training config from '%s' (model='%s')...", args.config, args.model)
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

    elif args.command == "info":
        print_cuda_info()

    else:
        print(get_combined_help_tables())


if __name__ == "__main__":
    main()
