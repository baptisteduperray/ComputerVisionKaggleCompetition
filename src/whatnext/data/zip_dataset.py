"""
Zip-backed VideoFrameDataset.

Reads JPEG frames directly from ``frames.zip`` instead of extracting to disk.
This is required because the NFS home filesystem has a ~300k inode quota, which
the 294k-file flat extraction would exceed.

Labels come from Kaggle CSVs (``train_video_labels.csv`` /
``val_video_labels.csv``) so the class index is authoritative regardless of the
folder prefix used inside the zip (the zip mixes two folder-numbering schemes).

Expected zip layout:

    train/<NNN_ClassName>/video_<id>/frame_NNN.jpg
    val/<NNN_ClassName>/video_<id>/frame_NNN.jpg
    test/video_<id>/frame_NNN.jpg

For train/val, the classname folder is ignored — we go by CSV. For test, there
is no class folder and no CSV; we discover video folders directly.

DataLoader workers open their own ZipFile after fork (handle is created lazily
on first ``__getitem__``).
"""

from __future__ import annotations

import csv as csv_mod
import io
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset


Sample = Tuple[str, int, List[str]]


def load_csv_labels(csv_path: Path) -> Dict[str, int]:
    """Return mapping ``video_name -> class_idx`` from a Kaggle labels CSV."""
    with csv_path.open(encoding="utf-8") as f:
        return {r["video_name"]: int(r["class_idx"]) for r in csv_mod.DictReader(f)}


def build_video_frame_index(zip_path: Path, split: str) -> Dict[str, List[str]]:
    """
    Scan the zip once. Return ``{video_name: [frame_member_paths_sorted]}`` for
    all ``{split}/.../video_<id>/frame_*.jpg`` entries.
    """
    index: Dict[str, List[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            if len(parts) < 3 or parts[0] != split:
                continue
            parent = parts[-2]
            if parent.startswith("video_"):
                index[parent].append(info.filename)
    for k in index:
        index[k].sort()
    return dict(index)


def collect_samples_from_csv(
    zip_path: Path, split: str, csv_path: Path
) -> List[Sample]:
    """
    Build ``(video_name, class_idx, sorted_frame_paths)`` for each row of the
    CSV whose video folder exists in the zip.
    """
    labels = load_csv_labels(csv_path)
    frame_idx = build_video_frame_index(zip_path, split)
    samples: List[Sample] = []
    missing = 0
    for name, cls in labels.items():
        frames = frame_idx.get(name)
        if not frames:
            missing += 1
            continue
        samples.append((name, cls, frames))
    if missing:
        print(
            f"[{split}] {missing} CSV entries had no matching video folder in the zip."
        )
    return samples


def collect_test_samples(
    zip_path: Path,
    exclude_csvs: Optional[List[Path]] = None,
) -> List[Sample]:
    """
    Unlabeled test split: one sample per ``test/video_<id>/`` folder.

    ``exclude_csvs`` — if the zip's test tree accidentally contains videos that
    also live in the Kaggle train/val CSVs (the public release has one such
    leftover), pass those CSVs here and the duplicates are dropped. This keeps
    the submission length aligned with what Kaggle expects.
    """
    idx = build_video_frame_index(zip_path, "test")
    excluded: set[str] = set()
    for csv_path in exclude_csvs or []:
        excluded.update(load_csv_labels(Path(csv_path)).keys())
    return [
        (name, 0, frames)
        for name, frames in sorted(idx.items())
        if name not in excluded
    ]


def _pick_frame_indices(num_available: int, num_frames: int) -> List[int]:
    if num_available <= 0:
        raise ValueError("Video has no frames.")
    if num_frames <= 0:
        raise ValueError("num_frames must be positive.")
    if num_available == 1:
        return [0] * num_frames
    positions = torch.linspace(0, num_available - 1, steps=num_frames)
    return [int(round(float(x))) for x in positions]


class VideoFrameDataset(Dataset):
    """Each DataLoader worker opens its own ZipFile on first access (post-fork)."""

    def __init__(
        self,
        zip_path: str | Path,
        samples: List[Sample],
        num_frames: int,
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.zip_path = str(Path(zip_path).resolve())
        self.samples = list(samples)
        self.num_frames = int(num_frames)
        self.transform = transform
        self._zip: Optional[zipfile.ZipFile] = None

    def __len__(self) -> int:
        return len(self.samples)

    def _zf(self) -> zipfile.ZipFile:
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path, "r")
        return self._zip

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        _video_name, label, frame_paths = self.samples[index]
        zf = self._zf()
        indices = _pick_frame_indices(len(frame_paths), self.num_frames)
        frames: List[torch.Tensor] = []
        for i in indices:
            with zf.open(frame_paths[i], "r") as f:
                data = f.read()
            image = Image.open(io.BytesIO(data)).convert("RGB")
            frames.append(self.transform(image))
        video_tensor = torch.stack(frames, dim=0)
        return video_tensor, torch.tensor(label, dtype=torch.long)
