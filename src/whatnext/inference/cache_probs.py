"""m4a — cache softmax probabilities on val + test for ensembling.

Loads an M4AClassifier checkpoint (EMA or SWA) and runs HFlip-TTA with the
18<->19 label swap applied to the flipped probabilities (only L/R-paired
classes; HFlip without swap mislabels ~1500 val samples on those two classes).

Output files match the layout used by `cache_eval_probs.py`:
    cache/_index_val.pt   (created if missing)
    cache/_index_test.pt  (created if missing)
    cache/{out_prefix}_val.pt   = {"probs": T, "ckpt": ..., "model_name": ...}
    cache/{out_prefix}_test.pt

This lets the resulting probs drop straight into the existing r9 / c40
simplex ensemble refit pipeline.

CLI:

    .venv/bin/python -m whatnext.inference.cache_probs \\
        --ckpt path/to/m4a_ft_swa.pt \\
        --out-prefix m4a_swa \\
        --batch-size 16 --num-workers 4
"""
from __future__ import annotations

import argparse
import io
import time
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from whatnext.models.mae2d_vitb import M4AClassifier
from whatnext.data.zip_dataset import (
    collect_samples_from_csv, collect_test_samples,
)


MAE_MEAN = (0.5, 0.5, 0.5)
MAE_STD = (0.5, 0.5, 0.5)


class EvalClipDataset(Dataset):
    """Center-crop / resize-only loader (no aug). 4 frames, MAE-normed."""

    def __init__(self, zip_path: str, samples, image_size: int = 224,
                 num_frames: int = 4):
        self.zip_path = zip_path
        self.samples = samples
        self.image_size = image_size
        self.num_frames = num_frames
        self._zf_ = None
        self.norm = T.Normalize(mean=list(MAE_MEAN), std=list(MAE_STD))

    def _zf(self):
        if self._zf_ is None:
            self._zf_ = zipfile.ZipFile(self.zip_path, "r")
        return self._zf_

    def _pick_indices(self, n_avail: int):
        if n_avail >= self.num_frames:
            step = n_avail / self.num_frames
            return [int(i * step + step / 2) for i in range(self.num_frames)]
        return list(range(n_avail)) + [n_avail - 1] * (self.num_frames - n_avail)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name, label, frame_paths = self.samples[idx]
        zf = self._zf()
        idxs = self._pick_indices(len(frame_paths))
        tensors = []
        for i in idxs:
            with zf.open(frame_paths[i], "r") as f:
                data = f.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img = TF.resize(img, [self.image_size, self.image_size])
            tensors.append(self.norm(TF.to_tensor(img)))
        return torch.stack(tensors, dim=0), label, name


def swap_18_19(probs: torch.Tensor) -> torch.Tensor:
    """Swap the prob mass between class 18 (Pulling L->R) and 19 (R->L).

    Use this on probabilities computed from the H-flipped clip.
    """
    out = probs.clone()
    out[:, 18] = probs[:, 19]
    out[:, 19] = probs[:, 18]
    return out


@torch.no_grad()
def infer_split(model, samples, zip_path, batch_size, num_workers,
                device, image_size=224, num_frames=4) -> torch.Tensor:
    ds = EvalClipDataset(zip_path, samples, image_size, num_frames)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True,
                        persistent_workers=num_workers > 0)
    chunks = []
    for clip, _y, _name in loader:
        clip = clip.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            p = F.softmax(model(clip).float(), dim=1)
            flipped = torch.flip(clip, dims=[-1])
            pf_raw = F.softmax(model(flipped).float(), dim=1)
            pf = swap_18_19(pf_raw)
            p = (p + pf) / 2.0
        chunks.append(p.cpu())
    return torch.cat(chunks, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True,
                    help="M4AClassifier ckpt (Stage 2 EMA or SWA)")
    ap.add_argument("--out-prefix", type=str, required=True,
                    help="Cache file prefix (e.g. 'm4a_swa')")
    ap.add_argument("--cache-dir", type=Path, default=Path("cache"))
    ap.add_argument("--zip-path", type=Path, default=Path("frames.zip"))
    ap.add_argument("--train-csv", type=Path,
                    default=Path("kaggle_data/train_video_labels.csv"))
    ap.add_argument("--val-csv", type=Path,
                    default=Path("kaggle_data/val_video_labels.csv"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--num-frames", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["val", "test"],
                    choices=["val", "test", "train"])
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model (defaults to ViT-B + 6 ST + 16 queries + 4 perceiver layers)
    # ckpt args dict is saved by m4a_finetune.py for resume-friendliness.
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    saved = ck.get("args", {}) if isinstance(ck, dict) else {}
    model = M4AClassifier(
        num_classes=int(saved.get("num_classes", 33)),
        num_st_layers=int(saved.get("num_st_layers", 6)),
        num_queries=int(saved.get("num_queries", 16)),
        num_perceiver_layers=int(saved.get("num_perceiver_layers", 4)),
        num_cross_attn=int(saved.get("num_cross_attn", 2)),
        head_dropout=float(saved.get("head_dropout", 0.30)),
        head_drop_path_max=float(saved.get("head_drop_path_max", 0.10)),
        backbone_drop_path_max=float(saved.get("backbone_drop_path_max", 0.30)),
        pair_direction=bool(saved.get("pair_direction", True)),
    ).to(device)
    state = ck["model"] if "model" in ck else ck
    # Strip AveragedModel "n_averaged" buffer if present in raw state
    state = {k: v for k, v in state.items() if k != "n_averaged"}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()

    for split in args.splits:
        if split == "val":
            samples = collect_samples_from_csv(args.zip_path, "val", args.val_csv)
        elif split == "train":
            samples = collect_samples_from_csv(args.zip_path, "train", args.train_csv)
        else:
            samples = collect_test_samples(args.zip_path,
                                           exclude_csvs=[args.train_csv, args.val_csv])
        # Write index (names + labels) if not present
        idx_out = args.cache_dir / f"_index_{split}.pt"
        if not idx_out.exists():
            names = [s[0] for s in samples]
            labels = torch.tensor([s[1] for s in samples], dtype=torch.long)
            torch.save({"names": names, "labels": labels}, idx_out)
            print(f"[idx] wrote {idx_out}", flush=True)

        t0 = time.monotonic()
        probs = infer_split(model, samples, str(args.zip_path),
                            args.batch_size, args.num_workers, device,
                            image_size=args.image_size, num_frames=args.num_frames)
        dt = time.monotonic() - t0
        out = args.cache_dir / f"{args.out_prefix}_{split}.pt"
        torch.save({
            "probs": probs, "ckpt": str(args.ckpt),
            "model_name": "m4a", "image_size": args.image_size,
            "num_frames": args.num_frames, "tta": "hflip+18_19_swap",
        }, out)
        if split == "val":
            labels = torch.tensor([s[1] for s in samples], dtype=torch.long)
            top1 = (probs.argmax(1) == labels).float().mean().item()
            print(f"[{split}] top1={top1:.4f}  ({dt:.0f}s)  -> {out}", flush=True)
        else:
            print(f"[{split}] {probs.shape[0]} samples  ({dt:.0f}s)  -> {out}", flush=True)


if __name__ == "__main__":
    main()
