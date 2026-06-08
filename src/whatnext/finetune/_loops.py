"""Shared training-loop helpers used by the Track A finetune entrypoints."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def make_lr(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    """Cosine schedule with linear warmup (per-step LambdaLR)."""
    def fn(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Top-1 accuracy over a ``(clip, label, name)`` loader."""
    model.eval()
    correct = total = 0
    for clip, y, _ in loader:
        clip = clip.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(clip)
            if isinstance(logits, tuple):
                logits = logits[0]
        correct += int((logits.argmax(1) == y).sum())
        total += y.size(0)
    return correct / max(1, total)
