"""Data loading and augmentation.

* ``zip_dataset`` — zip-backed, CSV-labelled dataset (eval / probability caching).
* ``clip_transforms`` — clip-coherent training dataset (18<->19 flip-aware).
* ``tta`` — test-time views (5-crop + horizontal flip with 18<->19 prob swap).
"""
from .zip_dataset import (
    VideoFrameDataset,
    collect_samples_from_csv,
    collect_test_samples,
    load_csv_labels,
    build_video_frame_index,
)
from .clip_transforms import ClipAugDataset, swap_lr_label, LR_SWAP_PAIR

__all__ = [
    "VideoFrameDataset",
    "collect_samples_from_csv",
    "collect_test_samples",
    "load_csv_labels",
    "build_video_frame_index",
    "ClipAugDataset",
    "swap_lr_label",
    "LR_SWAP_PAIR",
]
