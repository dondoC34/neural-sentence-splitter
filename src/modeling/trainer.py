"""Weighted CrossEntropyLoss and custom HuggingFace Trainer for imbalanced token boundary classification."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from transformers import Trainer


def compute_class_weights(
    labels_list: list[list[int]],
    smoothing: str = "sqrt",
    max_pos_weight: float = 10.0,
) -> torch.Tensor:
    """Compute class weights [1.0, w_1] dynamically from training token label frequencies."""
    count_zero = 0
    count_one = 0

    for seq in labels_list:
        for lbl in seq:
            if lbl == 0:
                count_zero += 1
            elif lbl == 1:
                count_one += 1

    if count_one == 0 or count_zero == 0 or smoothing == "none":
        return torch.tensor([1.0, 1.0], dtype=torch.float32)

    ratio = count_zero / count_one
    if smoothing == "sqrt":
        pos_weight = math.sqrt(ratio)
    elif smoothing == "linear":
        pos_weight = ratio
    else:
        raise ValueError(
            f"Unsupported class_weight_smoothing='{smoothing}'. Choose 'sqrt', 'linear', or 'none'."
        )

    pos_weight = min(max(pos_weight, 1.0), max_pos_weight)
    return torch.tensor([1.0, float(pos_weight)], dtype=torch.float32)


def compute_weighted_token_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    num_items_in_batch: int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute token-level CrossEntropyLoss in fp32 with class weights and ignore_index=-100.

    Handles `num_items_in_batch` for exact gradient accumulation scaling in Transformers >= 4.46.
    """
    logits_fp32 = logits.float()
    weight = (
        class_weights.to(device=logits_fp32.device, dtype=torch.float32)
        if class_weights is not None
        else None
    )

    if num_items_in_batch is not None:
        loss_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=-100, reduction="sum")
        return (
            loss_fn(logits_fp32.view(-1, logits_fp32.shape[-1]), labels.view(-1))
            / num_items_in_batch
        )

    loss_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=-100)
    return loss_fn(logits_fp32.view(-1, logits_fp32.shape[-1]), labels.view(-1))


class WeightedTokenClassificationTrainer(Trainer):
    """Custom HuggingFace Trainer that injects dynamic class weights into token CrossEntropyLoss."""

    def __init__(
        self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        """Override HuggingFace Trainer loss computation to apply class-weighted CrossEntropyLoss."""
        labels = inputs["labels"]
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        loss = compute_weighted_token_loss(
            outputs.logits,
            labels,
            class_weights=self.class_weights,
            num_items_in_batch=num_items_in_batch,
        )
        return (loss, outputs) if return_outputs else loss
