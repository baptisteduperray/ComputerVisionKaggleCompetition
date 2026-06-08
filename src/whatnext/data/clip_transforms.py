"""Clip-coherent training dataset for Track A (closed-world).

The single augmentation rule that matters on this task: the *same* random
parameters are sampled once per clip and applied identically to all four frames,
so the temporal signal is never broken across frames. Two task-specific choices
follow from the dataset:

* **No RandomResizedCrop.** Cropping can erase the small near-edge motion that
  distinguishes actions on only four frames, so frames are resized, not cropped.
* **Horizontal flip swaps labels 18 <-> 19.** Classes 18 ("Pulling left to
  right") and 19 ("Pulling right to left") are the only mirror pair in the set;
  flipping a clip without swapping its label mislabels ~1500 training clips.

Normalisation is MAE-style (mean = std = 0.5), matching the self-supervised
pretraining of the m4/m5 encoders.
"""
from __future__ import annotations

import io
import random
import zipfile
from typing import List, Tuple

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

MAE_MEAN = (0.5, 0.5, 0.5)
MAE_STD = (0.5, 0.5, 0.5)

# The only left/right mirror class pair in the dataset.
LR_SWAP_PAIR = (18, 19)


def swap_lr_label(label: int) -> int:
    """Swap label 18 <-> 19 (used when a clip is horizontally flipped)."""
    a, b = LR_SWAP_PAIR
    if label == a:
        return b
    if label == b:
        return a
    return label


def pick_frame_indices(n_avail: int, num_frames: int, is_training: bool) -> List[int]:
    """Choose ``num_frames`` indices from ``n_avail`` available frames.

    Training uses stochastic sampling within evenly spaced bins (light temporal
    jitter); evaluation uses deterministic bin centres. If fewer frames are
    available than requested, the last frame is repeated.
    """
    if n_avail >= num_frames:
        if is_training:
            bins = torch.linspace(0, n_avail, num_frames + 1).long().tolist()
            return [random.randint(bins[i], max(bins[i], bins[i + 1] - 1))
                    for i in range(num_frames)]
        step = n_avail / num_frames
        return [int(i * step + step / 2) for i in range(num_frames)]
    return list(range(n_avail)) + [n_avail - 1] * (num_frames - n_avail)


class ClipAugDataset(Dataset):
    """Four-frame clip-coherent augmentation dataset with MAE-style norm.

    Each item is ``(clip, label, name)`` where ``clip`` has shape
    ``(num_frames, 3, image_size, image_size)``. Augmentations (horizontal flip
    with 18<->19 label swap, Gaussian blur, ColorJitter) draw their parameters
    once per clip and replay them across the four frames.
    """

    def __init__(
        self,
        zip_path: str,
        samples: List[Tuple[str, int, list]],
        image_size: int = 224,
        num_frames: int = 4,
        is_training: bool = False,
        hflip_p: float = 0.5,
        cj_p: float = 0.5,
        cj_strength: float = 0.15,
        blur_p: float = 0.3,
    ):
        self.zip_path = zip_path
        self.samples = samples
        self.image_size = image_size
        self.num_frames = num_frames
        self.is_training = is_training
        self.hflip_p = hflip_p
        self.cj_p = cj_p
        self.cj_strength = cj_strength
        self.blur_p = blur_p
        self._zf_ = None
        self.norm = T.Normalize(mean=list(MAE_MEAN), std=list(MAE_STD))

    def _zf(self) -> zipfile.ZipFile:
        # Open the ZipFile lazily so each DataLoader worker gets its own handle.
        if self._zf_ is None:
            self._zf_ = zipfile.ZipFile(self.zip_path, "r")
        return self._zf_

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx):
        name, label, frame_paths = self.samples[idx]
        zf = self._zf()
        indices = pick_frame_indices(len(frame_paths), self.num_frames, self.is_training)
        pil_frames = []
        for i in indices:
            with zf.open(frame_paths[i], "r") as f:
                data = f.read()
            pil_frames.append(Image.open(io.BytesIO(data)).convert("RGB"))

        if not self.is_training:
            tensors = [self.norm(TF.to_tensor(
                TF.resize(img, [self.image_size, self.image_size]))) for img in pil_frames]
            return torch.stack(tensors, dim=0), label, name

        # Sample one set of augmentation parameters for the whole clip.
        do_flip = random.random() < self.hflip_p
        if do_flip:
            label = swap_lr_label(label)
        do_blur = random.random() < self.blur_p
        blur_sigma = random.uniform(0.1, 1.5) if do_blur else 0.0
        do_cj = random.random() < self.cj_p
        if do_cj:
            cj = T.ColorJitter(
                brightness=self.cj_strength, contrast=self.cj_strength,
                saturation=self.cj_strength, hue=min(0.03, self.cj_strength / 5),
            )
            fn_idx, b, c, s, hh = cj.get_params(
                cj.brightness, cj.contrast, cj.saturation, cj.hue)

        tensors = []
        for img in pil_frames:
            img = TF.resize(img, [self.image_size, self.image_size])
            if do_flip:
                img = TF.hflip(img)
            if do_blur:
                img = TF.gaussian_blur(img, kernel_size=5, sigma=blur_sigma)
            if do_cj:
                for op in fn_idx:
                    if op == 0:
                        img = TF.adjust_brightness(img, b)
                    elif op == 1:
                        img = TF.adjust_contrast(img, c)
                    elif op == 2:
                        img = TF.adjust_saturation(img, s)
                    elif op == 3:
                        img = TF.adjust_hue(img, hh)
            tensors.append(self.norm(TF.to_tensor(img)))
        return torch.stack(tensors, dim=0), label, name


# Backwards-compatible alias (the original research code called it M4AClipDataset).
M4AClipDataset = ClipAugDataset
