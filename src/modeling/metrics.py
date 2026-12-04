"""Evaluation metrics for token-level boundary detection (class 1), threshold calibration, and exact sentence matching."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def _softmax_prob_one(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax returning P(y = 1) along the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals[..., 1] / np.sum(exp_vals, axis=-1)


def compute_token_boundary_metrics(
    eval_pred: Any,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute Precision, Recall, and F1 on the positive boundary class (label == 1) at `threshold`."""
    if hasattr(eval_pred, "predictions") and hasattr(eval_pred, "label_ids"):
        logits = np.asarray(eval_pred.predictions)
        labels = np.asarray(eval_pred.label_ids)
    else:
        raw_logits, raw_labels = eval_pred
        logits = np.asarray(raw_logits)
        labels = np.asarray(raw_labels)

    probs_one = _softmax_prob_one(np.asarray(logits))
    preds = (probs_one >= threshold).astype(np.int64)

    valid_mask = labels != -100
    valid_labels = labels[valid_mask]
    valid_preds = preds[valid_mask]

    if len(valid_labels) == 0:
        return {
            "precision_boundary": 0.0,
            "recall_boundary": 0.0,
            "f1_boundary": 0.0,
            "accuracy_token": 0.0,
        }

    precision, recall, f1, _ = precision_recall_fscore_support(
        valid_labels,
        valid_preds,
        pos_label=1,
        average="binary",
        zero_division=0.0,
    )
    acc = accuracy_score(valid_labels, valid_preds)

    return {
        "precision_boundary": float(precision),
        "recall_boundary": float(recall),
        "f1_boundary": float(f1),
        "accuracy_token": float(acc),
    }


def find_best_threshold(
    logits: Any,
    labels: Any,
    candidates: list[float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Grid-search the probability threshold maximizing token-level `f1_boundary` on validation."""
    logits_arr = np.asarray(logits)
    labels_arr = np.asarray(labels)
    if candidates is None:
        candidates = [round(0.10 + 0.05 * i, 2) for i in range(18)]  # 0.10 .. 0.95

    best_threshold = 0.5
    best_metrics = compute_token_boundary_metrics((logits_arr, labels_arr), threshold=0.5)

    for thr in candidates:
        metrics = compute_token_boundary_metrics((logits_arr, labels_arr), threshold=thr)
        if metrics["f1_boundary"] > best_metrics["f1_boundary"]:
            best_threshold = thr
            best_metrics = metrics

    return best_threshold, best_metrics


def calibrate_effective_max_length(
    train_token_lengths: list[int],
    current_max_length: int,
    percentile: float = 95.0,
    min_max_length: int = 64,
) -> int:
    """Compute a safe inference `max_length` from the observed training token-length distribution.

    Caps `current_max_length` to the given percentile of training sequence lengths (floored at
    `min(min_max_length, current_max_length)`) so models with learned absolute position embeddings
    do not extrapolate into rarely-trained tail positions during sliding-window inference.
    """
    if not train_token_lengths:
        return current_max_length

    p_val = int(round(float(np.percentile(train_token_lengths, percentile))))
    floor_val = min(min_max_length, current_max_length)
    return max(floor_val, min(current_max_length, p_val))


def compute_exact_sentence_metrics(
    predicted_lists: list[list[str]],
    gold_lists: list[list[str]],
) -> dict[str, float]:
    """Compute end-to-end sentence-level Precision, Recall, and F1 across evaluation blocks."""
    true_positives = 0
    total_predicted = 0
    total_gold = 0

    for preds, golds in zip(predicted_lists, gold_lists, strict=True):
        norm_preds = [p.strip() for p in preds if p.strip()]
        norm_golds = [g.strip() for g in golds if g.strip()]

        total_predicted += len(norm_preds)
        total_gold += len(norm_golds)

        remaining_golds = list(norm_golds)
        for p in norm_preds:
            if p in remaining_golds:
                true_positives += 1
                remaining_golds.remove(p)

    precision = true_positives / total_predicted if total_predicted > 0 else 0.0
    recall = true_positives / total_gold if total_gold > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "exact_sentence_precision": float(precision),
        "exact_sentence_recall": float(recall),
        "exact_sentence_f1": float(f1),
    }
