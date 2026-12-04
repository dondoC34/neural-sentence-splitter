"""Unit tests for dynamic class weights, weighted CrossEntropyLoss, boundary metrics, and threshold calibration."""

import numpy as np
import torch
from transformers import TrainerControl, TrainerState, TrainingArguments

from nssp.modeling.callbacks import EarlyStoppingWindowCallback
from nssp.modeling.metrics import (
    calibrate_effective_max_length,
    compute_exact_sentence_metrics,
    compute_token_boundary_metrics,
    find_best_threshold,
)
from nssp.modeling.trainer import (
    compute_class_weights,
    compute_weighted_token_loss,
)


def test_compute_class_weights_handles_imbalance_and_ignores_minus_100() -> None:
    """Class weights should weight class 1 higher than class 0 and ignore -100 labels."""
    labels = [[-100] + [0] * 50 + [1, 0] + [-100], [-100] + [0] * 49 + [1, 1, 1] + [-100]]
    weights = compute_class_weights(labels, smoothing="sqrt", max_pos_weight=10.0)

    assert weights.shape == (2,)
    assert torch.isclose(weights[0], torch.tensor(1.0))
    assert torch.isclose(weights[1], torch.tensor(5.0), atol=1e-4)


def test_compute_weighted_token_loss_ignores_special_tokens() -> None:
    """Weighted CrossEntropyLoss must ignore -100 positions and apply class weights."""
    logits = torch.tensor(
        [
            [
                [10.0, -10.0],  # [CLS] -> label -100 (ignored)
                [2.0, -2.0],  # token 1 -> label 0
                [-2.0, 2.0],  # token 2 -> label 1
                [-10.0, 10.0],  # [SEP] -> label -100 (ignored)
            ]
        ],
        requires_grad=True,
    )
    labels = torch.tensor([[-100, 0, 1, -100]])
    class_weights = torch.tensor([1.0, 4.0])

    loss = compute_weighted_token_loss(logits, labels, class_weights)
    assert loss.ndim == 0
    assert loss.item() > 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[0, 0] == 0.0)
    assert torch.all(logits.grad[0, 3] == 0.0)


def test_compute_token_boundary_metrics_and_threshold_calibration() -> None:
    """Verify token-level F1 on class 1, threshold tuning, and end-to-end exact sentence F1."""
    # Gold: [0, 1, 0, 1]; probs_one ~ [0.002, 0.997, 0.62, 0.88]
    # At threshold 0.50: pred [0, 1, 1, 1] -> FP on token 3 (F1 = 0.8)
    # At threshold 0.75: pred [0, 1, 0, 1] -> perfect F1 = 1.0
    logits = np.array(
        [
            [
                [5.0, -5.0],  # -100
                [3.0, -3.0],  # gold 0, p1 ~ 0.002
                [-3.0, 3.0],  # gold 1, p1 ~ 0.997
                [0.0, 0.5],  # gold 0, p1 ~ 0.622 (over-split at 0.5)
                [0.0, 2.0],  # gold 1, p1 ~ 0.881
                [5.0, -5.0],  # -100
            ]
        ]
    )
    labels = np.array([[-100, 0, 1, 0, 1, -100]])

    metrics_default = compute_token_boundary_metrics((logits, labels), threshold=0.5)
    assert np.isclose(metrics_default["f1_boundary"], 0.8)

    best_thr, best_metrics = find_best_threshold(logits, labels)
    assert best_thr >= 0.65
    assert np.isclose(best_metrics["f1_boundary"], 1.0)

    pred_sentences = [["Hello world.", "How are you?"]]
    gold_sentences = [["Hello world.", "How are you?"]]
    sent_metrics = compute_exact_sentence_metrics(pred_sentences, gold_sentences)
    assert sent_metrics["exact_sentence_f1"] == 1.0


def test_early_stopping_window_callback_stops_and_restores_best_weights(tmp_path) -> None:
    """EarlyStoppingWindowCallback must stop after window_steps non-improving evals and restore best weights."""
    model = torch.nn.Linear(2, 2)
    args = TrainingArguments(output_dir=str(tmp_path), report_to="none")
    state = TrainerState()
    control = TrainerControl()
    cb = EarlyStoppingWindowCallback(window_steps=2, metric_name="eval_f1_boundary")

    # Eval 1: best = 0.80 -> snapshot weight = 1.0
    with torch.no_grad():
        model.weight.fill_(1.0)
    state.global_step = 10
    cb.on_evaluate(args, state, control, metrics={"eval_f1_boundary": 0.80}, model=model)
    assert not control.should_training_stop
    assert cb.best_step == 10

    # Eval 2: worse (0.75) -> no_improvement = 1/2, weights drifted to 2.0
    with torch.no_grad():
        model.weight.fill_(2.0)
    state.global_step = 20
    cb.on_evaluate(args, state, control, metrics={"eval_f1_boundary": 0.75}, model=model)
    assert not control.should_training_stop

    # Eval 3: worse (0.70) -> no_improvement = 2/2 -> triggers stop!
    with torch.no_grad():
        model.weight.fill_(3.0)
    state.global_step = 30
    cb.on_evaluate(args, state, control, metrics={"eval_f1_boundary": 0.70}, model=model)
    assert control.should_training_stop

    # on_train_end restores best weights (1.0) from step 10
    cb.on_train_end(args, state, control, model=model)
    assert torch.allclose(model.weight, torch.ones_like(model.weight))


def test_calibrate_effective_max_length_respects_percentile_floor_and_cap() -> None:
    """calibrate_effective_max_length must cap to p95, respect floor, and never exceed current_max_length."""
    # 95 sequences of len 120, 5 outliers of len 450 -> p95 ~ 120..250
    lengths = [120] * 95 + [240] * 4 + [450]
    calibrated = calibrate_effective_max_length(
        lengths, current_max_length=512, percentile=95.0, min_max_length=64
    )
    assert 120 <= calibrated <= 240

    # Very short sequences should respect min_max_length floor (64)
    assert (
        calibrate_effective_max_length([20, 25, 30], current_max_length=512, min_max_length=64)
        == 64
    )

    # Never exceeds current_max_length
    assert calibrate_effective_max_length([500, 510, 512], current_max_length=256) == 256
