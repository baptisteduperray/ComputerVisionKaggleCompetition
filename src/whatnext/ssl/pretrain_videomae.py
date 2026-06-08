"""m5 Stage 1 — VideoMAE-S tube-MAE pretrain on frames.zip.

Pretrains a ViT-S/16 + 3D tube patch_embed (16x16x2) on full 4-frame CLIPS
from frames.zip — challenge data only, Track A compliant.

Each sample = one clip (4 frames stacked). Masking is random per-tube
(2 temporal × 14×14 spatial = 392 tubes per clip; mask 75% = 294 masked).

This is the SSL cascade driver: the --resume vs --init-encoder dual loader is
the cascade mechanism. --resume restores model+opt+sched (continue a run);
--init-encoder loads encoder-only weights with a fresh decoder (warm-start a
new stage from a previous encoder).

CLI:
    python -m whatnext.ssl.pretrain_videomae \\
        --tmp /tmp/$USER/m5 --epochs 200 --batch-size 32 --num-workers 6
"""
from __future__ import annotations

import argparse
import io
import math
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from whatnext.models.videomae_vits import MaskedAutoencoderVideoMAE


MAE_MEAN = (0.5, 0.5, 0.5)
MAE_STD = (0.5, 0.5, 0.5)


class ClipFramesZipDataset(Dataset):
    """All 4-frame CLIPS inside frames.zip — no labels."""

    def __init__(self, zip_path: str, image_size: int = 224, num_frames: int = 4):
        self.zip_path = zip_path
        self.image_size = image_size
        self.num_frames = num_frames
        # Build (video_dir, [frame_paths_sorted])
        z = zipfile.ZipFile(zip_path)
        from collections import defaultdict
        idx: dict[str, list[str]] = defaultdict(list)
        for info in z.infolist():
            if info.is_dir() or not info.filename.endswith(".jpg"):
                continue
            parts = info.filename.split("/")
            # Look for video_<id> folder
            for p in parts:
                if p.startswith("video_"):
                    idx[p].append(info.filename)
                    break
        z.close()
        self.clips: list[tuple[str, list[str]]] = []
        for vid, frames in idx.items():
            frames.sort()
            if len(frames) >= 1:
                self.clips.append((vid, frames))
        print(f"[ds] {len(self.clips)} clips (videos) in {zip_path}", flush=True)
        self._zip = None
        self.mean = torch.tensor(MAE_MEAN).view(3, 1, 1)
        self.std = torch.tensor(MAE_STD).view(3, 1, 1)

    def _zf(self):
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        return self._zip

    def __len__(self):
        return len(self.clips)

    def _pick_indices(self, n_avail: int) -> list[int]:
        if n_avail >= self.num_frames:
            step = n_avail / self.num_frames
            return [int(i * step + step / 2) for i in range(self.num_frames)]
        return list(range(n_avail)) + [n_avail - 1] * (self.num_frames - n_avail)

    def __getitem__(self, idx):
        zf = self._zf()
        vid, frames = self.clips[idx]
        idxs = self._pick_indices(len(frames))
        tensors = []
        for i in idxs:
            with zf.open(frames[i]) as f:
                data = f.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            if img.size != (self.image_size, self.image_size):
                img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            arr = np.array(img, dtype=np.uint8)
            t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
            t = (t - self.mean) / self.std
            tensors.append(t)
        clip = torch.stack(tensors, dim=0)  # (T, 3, H, W)
        # Random temporal-reverse? Not for video where direction matters.
        # Random hflip 0.5
        if random.random() < 0.5:
            clip = torch.flip(clip, dims=[3])
        return clip


def make_lr(opt, total_steps: int, warmup_steps: int):
    def fn(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip-path", type=str, default="frames.zip")
    p.add_argument("--tmp", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32,
                   help="clips per batch (each is 4 frames)")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=20)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-encoder", type=Path, default=None,
                   help="Load encoder-only weights (no opt/sched); fresh decoder.")
    # ViT-S defaults
    p.add_argument("--embed-dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--tubelet-size", type=int, default=2)
    p.add_argument("--decoder-embed-dim", type=int, default=256)
    p.add_argument("--decoder-depth", type=int, default=4)
    p.add_argument("--decoder-num-heads", type=int, default=8)
    args = p.parse_args()

    args.tmp.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"

    ds = ClipFramesZipDataset(args.zip_path)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        drop_last=True, persistent_workers=args.num_workers > 0,
    )

    model = MaskedAutoencoderVideoMAE(
        embed_dim=args.embed_dim, depth=args.depth, num_heads=args.num_heads,
        tubelet_size=args.tubelet_size,
        decoder_embed_dim=args.decoder_embed_dim,
        decoder_depth=args.decoder_depth,
        decoder_num_heads=args.decoder_num_heads,
    ).to(device)
    print(f"[mae] {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, "
          f"embed_dim={args.embed_dim}, tubelet={args.tubelet_size}", flush=True)

    no_decay_keys = {"cls_token", "pos_embed", "mask_token", "decoder_pos_embed"}
    decay, no_decay = [], []
    for n, p_ in model.named_parameters():
        if n in no_decay_keys or "bias" in n or "norm" in n.lower():
            no_decay.append(p_)
        else:
            decay.append(p_)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.95))
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs
    sched = make_lr(opt, total_steps, warmup_steps)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    start_epoch = 0
    best_loss = float("inf")
    if args.resume and args.resume.is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if scaler and "scaler" in ck and ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_loss = float(ck.get("best_loss", float("inf")))
        print(f"[mae] resumed from ep {start_epoch - 1}, best_loss={best_loss:.4f}", flush=True)
    elif args.init_encoder and args.init_encoder.is_file():
        ck = torch.load(args.init_encoder, map_location="cpu", weights_only=False)
        src = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        miss, unex = model.load_state_dict(src, strict=False)
        loaded = len(src) - len(unex)
        print(f"[mae] init-encoder: loaded={loaded} unexpected={len(unex)} "
              f"missing={len(miss)} (decoder fresh)", flush=True)

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0; n = 0
        t0 = time.monotonic()
        for clips in loader:
            clips = clips.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                # bf16 has fp32 range → no overflow on tube reconstruction.
                # No GradScaler needed (bf16 doesn't need loss scaling).
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(clips, mask_ratio=args.mask_ratio)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            else:
                loss = model(clips, mask_ratio=args.mask_ratio)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            step += 1
            running += float(loss) * clips.size(0); n += clips.size(0)
            if step % args.log_every == 0:
                lr_now = sched.get_last_lr()[0]
                print(f"  step {step}  ep {epoch+1}/{args.epochs}  loss={loss.item():.4f}  lr={lr_now:.2e}", flush=True)
        avg = running / max(1, n)
        elapsed = time.monotonic() - t0
        print(f"== ep {epoch+1}/{args.epochs}  avg_loss={avg:.4f}  best={best_loss:.4f}  ({elapsed:.0f}s)", flush=True)
        save_now = (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs
        if avg < best_loss:
            best_loss = avg
            torch.save({"model": model.state_dict(), "epoch": epoch, "loss": avg,
                        "best_loss": best_loss, "args": vars(args),
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict() if scaler else None},
                       args.tmp / "m5_pretrain_best.pt")
        if save_now:
            torch.save({"model": model.state_dict(), "epoch": epoch, "loss": avg,
                        "best_loss": best_loss, "args": vars(args),
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict() if scaler else None},
                       args.tmp / f"m5_pretrain_ep{epoch+1}.pt")
    print(f"[mae] done. best_loss={best_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
