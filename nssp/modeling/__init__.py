"""Modeling utilities: unified NeuralSentenceSplitter, weighted trainer, binary serialization, metrics, and Model Card."""

from nssp.modeling.callbacks import EarlyStoppingWindowCallback
from nssp.modeling.metrics import (
    calibrate_effective_max_length,
    compute_exact_sentence_metrics,
    compute_token_boundary_metrics,
    find_best_threshold,
)
from nssp.modeling.model_card import generate_model_card
from nssp.modeling.serialization import (
    build_model_run_dir,
    find_latest_binary,
    load_binary,
    load_pretrained_cache_first,
    resolve_weights_filename,
    save_binary,
)
from nssp.modeling.splitter import NeuralSentenceSplitter
from nssp.modeling.trainer import (
    WeightedTokenClassificationTrainer,
    compute_class_weights,
    compute_weighted_token_loss,
)

__all__ = [
    "EarlyStoppingWindowCallback",
    "NeuralSentenceSplitter",
    "WeightedTokenClassificationTrainer",
    "build_model_run_dir",
    "calibrate_effective_max_length",
    "compute_class_weights",
    "compute_exact_sentence_metrics",
    "compute_token_boundary_metrics",
    "compute_weighted_token_loss",
    "find_best_threshold",
    "find_latest_binary",
    "generate_model_card",
    "load_binary",
    "load_pretrained_cache_first",
    "resolve_weights_filename",
    "save_binary",
]
