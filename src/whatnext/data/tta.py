"""Test-time augmentation views (model-agnostic).

The standard inference protocol averages probabilities over 5 spatial crops
(top-left, top-right, bottom-left, bottom-right, centre) at a slight zoom, each
also evaluated horizontally flipped, for up to 10 views. Flipped views must have
their class-18 / class-19 probability mass swapped back (the left/right mirror
pair), otherwise those two classes are corrupted.

Build the per-frame transforms here, run your model over each, then combine with
``swap_lr_probs`` (on flipped views) and average.
"""
from __future__ import annotations

from typing import Iterator, Tuple

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from whatnext.data.clip_transforms import LR_SWAP_PAIR

FIVE_CROP_POSITIONS = ("tl", "tr", "bl", "br", "c")
DEFAULT_SCALE = 1.143  # 256 / 224: resize to a slightly larger square, then crop


def make_crop_transform(image_size: int, scale: float, position: str,
                        mean, std, hflip: bool) -> T.Compose:
    """A per-frame transform that resizes to ``image_size*scale`` and crops one
    of the five fixed positions, optionally with a horizontal flip."""
    resized = int(round(image_size * scale))
    crop = image_size
    offsets = {
        "tl": (0, 0),
        "tr": (0, resized - crop),
        "bl": (resized - crop, 0),
        "br": (resized - crop, resized - crop),
        "c": ((resized - crop) // 2, (resized - crop) // 2),
    }
    if position not in offsets:
        raise ValueError(f"unknown crop position {position!r}")
    top, left = offsets[position]
    ops = [T.Resize((resized, resized)),
           T.Lambda(lambda im: TF.crop(im, top, left, crop, crop))]
    if hflip:
        ops.append(T.RandomHorizontalFlip(p=1.0))
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(ops)


def swap_lr_probs(probs: torch.Tensor) -> torch.Tensor:
    """Swap the class-18 / class-19 columns of a (N, C) probability tensor.

    Apply to the predictions of horizontally flipped views before averaging.
    """
    a, b = LR_SWAP_PAIR
    out = probs.clone()
    out[:, a], out[:, b] = probs[:, b], probs[:, a]
    return out


def five_crop_views(image_size: int, mean, std, *, scale: float = DEFAULT_SCALE,
                    include_flip: bool = True
                    ) -> Iterator[Tuple[str, bool, T.Compose]]:
    """Yield ``(position, is_flipped, transform)`` for every TTA view."""
    flips = (False, True) if include_flip else (False,)
    for position in FIVE_CROP_POSITIONS:
        for flip in flips:
            yield position, flip, make_crop_transform(
                image_size, scale, position, mean, std, flip)
