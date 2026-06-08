"""Metric helpers."""
from __future__ import annotations
from typing import Tuple
import torch


@torch.no_grad()
def accuracy_topk(logits: torch.Tensor, targets: torch.Tensor,
                  topk: Tuple[int, ...] = (1, 5)) -> Tuple[torch.Tensor, ...]:
    """Top-k accuracy for each k in ``topk``. logits (B, C), targets (B,)."""
    max_k = max(topk)
    batch_size = targets.size(0)
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    return tuple(correct[:k].reshape(-1).float().sum() / batch_size for k in topk)
