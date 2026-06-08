"""m4a Stage 1 — MAE-B/16 pretrain on frames.zip.

Pretrains a ViT-B/16 (768d, 12 blocks, 12 heads) MAE encoder from random init
on the ~234k individual frames inside frames.zip. Decoder is 384d * 4 blocks.

Track A friendly: NO external pretraining data, only the challenge frames.

Per-frame [0.5,0.5,0.5] / [0.5,0.5,0.5] normalisation (MAE convention).

CLI (typical invocation):

    python -m whatnext.ssl.pretrain_mae2d \\
        --tmp runs/m4a \\
        --epochs 200 --batch-size 128 --num-workers 6
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from whatnext.models.mae2d_vitb import MaskedAutoencoderViT


MAE_MEAN = (0.5, 0.5, 0.5)
MAE_STD = (0.5, 0.5, 0.5)


class FramesZipDataset(Dataset):
    def __init__(self, zip_path: str, image_size: int = 224):
        self.zip_path = zip_path
        self.image_size = image_size
        z = zipfile.ZipFile(zip_path)
        self.frames: list[str] = [
            n for n in z.namelist()
            if n.endswith(".jpg") and "/frame_" in n
        ]
        z.close()
        print(f"[ds] {len(self.frames)} frames in {zip_path}", flush=True)
        self._zip = None
        mean = torch.tensor(MAE_MEAN).view(3, 1, 1)
        std = torch.tensor(MAE_STD).view(3, 1, 1)
        self.register_norm = (mean, std)

    def _zf(self):
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        return self._zip

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        zf = self._zf()
        with zf.open(self.frames[idx]) as f:
            img = Image.open(f).convert("RGB")
            if img.size != (self.image_size, self.image_size):
                img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            arr = np.array(img, dtype=np.uint8)  # writable copy
        x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        if random.random() < 0.5:
            x = torch.flip(x, dims=[2])
        mean, std = self.register_norm
        return (x - mean) / std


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
    p.add_argument("--tmp", type=Path, required=True,
                   help="Local directory for ckpts")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=20)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--mask-kind", choices=["random", "block"], default="random")
    p.add_argument("--block-size", type=int, default=2,
                   help="block size for block masking (in patches; 2=2x2 patches per block)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    # ViT-B defaults (override for ViT-S if needed)
    p.add_argument("--embed-dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--num-heads", type=int, default=12)
    p.add_argument("--decoder-embed-dim", type=int, default=384)
    p.add_argument("--decoder-depth", type=int, default=4)
    p.add_argument("--decoder-num-heads", type=int, default=12)
    args = p.parse_args()

    args.tmp.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"

    ds = FramesZipDataset(args.zip_path)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        drop_last=True, persistent_workers=args.num_workers > 0,
    )

    model = MaskedAutoencoderViT(
        embed_dim=args.embed_dim, depth=args.depth, num_heads=args.num_heads,
        decoder_embed_dim=args.decoder_embed_dim,
        decoder_depth=args.decoder_depth,
        decoder_num_heads=args.decoder_num_heads,
    ).to(device)
    nparams = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[mae] {nparams:.1f}M params, embed_dim={args.embed_dim}, depth={args.depth}", flush=True)

    no_decay_keys = {"cls_token", "pos_embed", "mask_token", "decoder_pos_embed"}
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if n in no_decay_keys or "bias" in n or "norm" in n.lower():
            no_decay.append(p)
        else:
            decay.append(p)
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

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        n = 0
        t0 = time.monotonic()
        for x in loader:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = model(x, mask_ratio=args.mask_ratio,
                                 mask_kind=args.mask_kind, block_size=args.block_size)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss = model(x, mask_ratio=args.mask_ratio,
                             mask_kind=args.mask_kind, block_size=args.block_size)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            step += 1
            running += float(loss) * x.size(0)
            n += x.size(0)
            if step % args.log_every == 0:
                lr_now = sched.get_last_lr()[0]
                print(f"  step {step}  ep {epoch+1}/{args.epochs}  "
                      f"loss={loss.item():.4f}  lr={lr_now:.2e}", flush=True)
        avg = running / max(1, n)
        elapsed = time.monotonic() - t0
        print(f"== ep {epoch+1}/{args.epochs}  avg_loss={avg:.4f}  "
              f"best={best_loss:.4f}  ({elapsed:.0f}s)", flush=True)

        save_now = (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs
        if avg < best_loss:
            best_loss = avg
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch, "loss": avg, "best_loss": best_loss,
                "args": vars(args), "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler else None,
            }, args.tmp / "m4a_pretrain_best.pt")
        if save_now:
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch, "loss": avg, "best_loss": best_loss,
                "args": vars(args), "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler else None,
            }, args.tmp / f"m4a_pretrain_ep{epoch+1}.pt")
    print(f"[mae] done. best_loss={best_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
