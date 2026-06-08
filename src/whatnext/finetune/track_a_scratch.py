"""
Track A (closed world): train a per-frame timm backbone FROM SCRATCH +
temporal head with a strong regularization recipe (MixUp + CutMix +
RandAugment + ColorJitter + label smoothing + EMA).

Usage:
    python -m whatnext.finetune.track_a_scratch \\
        --backbone convnext_tiny --temporal lstm --lstm-hidden 512 \\
        --epochs 60 --batch-size 32 --image-size 224 \\
        --ckpt /abs/ckpts/c9_convnext_tiny_scratch_lstm.pt \\
        --val-cache /abs/cache/c9_convnext_tiny_scratch_lstm_val.pt

Mission constraints:
- pretrained=False is enforced; the script will refuse to set it to True so
  Track A cannot be silently violated.
- Only writes files prefixed with c9_*.
- Evaluates on val_csv (Kaggle 6745-row val set) each epoch and tracks the
  best-EMA top-1; that ckpt is the one cached for the ensemble.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from whatnext.data.zip_dataset import collect_samples_from_csv
from whatnext.models.encoders_2d import TimmBackbone


# --------------------------------------------------------------------------
# Clip-coherent augmentation dataset
# --------------------------------------------------------------------------
class ClipAugDataset(Dataset):
    """Reads N frames from frames.zip and applies the SAME augment params to
    every frame of one clip (so temporal coherence is preserved)."""

    def __init__(
        self,
        zip_path: str,
        samples: List[Tuple[str, int, List[str]]],
        num_frames: int,
        image_size: int,
        is_training: bool,
        rand_augment_magnitude: int = 9,
        rand_augment_n: int = 2,
        cj_strength: float = 0.3,
        rrc_scale_low: float = 0.7,
    ) -> None:
        self.zip_path = zip_path
        self.samples = samples
        self.num_frames = num_frames
        self.image_size = image_size
        self.is_training = is_training
        self.cj_strength = cj_strength
        self.rrc_scale_low = rrc_scale_low
        # One RandAugment instance shared (it stochastically picks ops at __call__).
        # We apply per-clip by sampling its (op, mag) selection ourselves below.
        self._randaug = T.RandAugment(num_ops=rand_augment_n, magnitude=rand_augment_magnitude)
        # Standard ImageNet-style normalization used everywhere in this repo for from-scratch
        # training; the network learns its own statistics around these.
        self._normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        self._zip = None

    def __len__(self) -> int:
        return len(self.samples)

    def _zf(self) -> zipfile.ZipFile:
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path, "r")
        return self._zip

    def _pick_indices(self, n_avail: int) -> List[int]:
        if n_avail <= 0:
            raise ValueError("Empty video.")
        if n_avail == 1:
            return [0] * self.num_frames
        positions = torch.linspace(0, n_avail - 1, steps=self.num_frames)
        return [int(round(float(x))) for x in positions]

    def __getitem__(self, idx: int):
        _name, label, frame_paths = self.samples[idx]
        zf = self._zf()
        indices = self._pick_indices(len(frame_paths))
        pil_frames: List[Image.Image] = []
        for i in indices:
            with zf.open(frame_paths[i], "r") as f:
                data = f.read()
            pil_frames.append(Image.open(io.BytesIO(data)).convert("RGB"))

        if self.is_training:
            # 1) Pick RandomResizedCrop params once for the whole clip.
            i, j, h, w = T.RandomResizedCrop.get_params(
                pil_frames[0],
                scale=(self.rrc_scale_low, 1.0),
                ratio=(0.85, 1.15),
            )
            do_flip = torch.rand(1).item() < 0.5
            if do_flip:
                # L/R label swap: kaggle 18/19 = pulling L→R / R→L
                if label == 18: label = 19
                elif label == 19: label = 18
            # 2) ColorJitter: sample params once per clip.
            cj = T.ColorJitter(
                brightness=self.cj_strength,
                contrast=self.cj_strength,
                saturation=self.cj_strength,
                hue=min(0.05, self.cj_strength / 6),
            )
            (
                fn_idx,
                brightness_factor,
                contrast_factor,
                saturation_factor,
                hue_factor,
            ) = cj.get_params(cj.brightness, cj.contrast, cj.saturation, cj.hue)
            # 3) RandAugment: sample its per-clip seed by drawing random state once.
            ra_state = torch.randint(0, 2**31 - 1, (1,)).item()

            tensor_frames: List[torch.Tensor] = []
            for img in pil_frames:
                img = TF.resized_crop(
                    img, i, j, h, w, [self.image_size, self.image_size]
                )
                if do_flip:
                    img = TF.hflip(img)
                # Apply ColorJitter with the sampled params.
                for fid in fn_idx:
                    fid = int(fid)
                    if fid == 0 and brightness_factor is not None:
                        img = TF.adjust_brightness(img, float(brightness_factor))
                    elif fid == 1 and contrast_factor is not None:
                        img = TF.adjust_contrast(img, float(contrast_factor))
                    elif fid == 2 and saturation_factor is not None:
                        img = TF.adjust_saturation(img, float(saturation_factor))
                    elif fid == 3 and hue_factor is not None:
                        img = TF.adjust_hue(img, float(hue_factor))
                # Apply RandAugment with same state across frames.
                rng_state = torch.get_rng_state()
                torch.manual_seed(ra_state)
                img = self._randaug(img)
                torch.set_rng_state(rng_state)
                t = TF.to_tensor(img)
                t = self._normalize(t)
                tensor_frames.append(t)
            video = torch.stack(tensor_frames, dim=0)  # (T, C, H, W)
        else:
            tensor_frames = []
            for img in pil_frames:
                img = TF.resize(img, [self.image_size, self.image_size])
                t = TF.to_tensor(img)
                t = self._normalize(t)
                tensor_frames.append(t)
            video = torch.stack(tensor_frames, dim=0)
        return video, torch.tensor(label, dtype=torch.long)


# --------------------------------------------------------------------------
# MixUp / CutMix on (B, T, C, H, W) — same lambda across the T dim.
# --------------------------------------------------------------------------
def mixup_cutmix(
    images: torch.Tensor,
    labels: torch.Tensor,
    mixup_alpha: float,
    cutmix_alpha: float,
    p_mix: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Returns (mixed_images, labels_a, labels_b, lam)."""
    if torch.rand(1).item() >= p_mix:
        return images, labels, labels, 1.0
    B = images.size(0)
    idx = torch.randperm(B, device=images.device)
    if torch.rand(1).item() < 0.5 and mixup_alpha > 0:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        mixed = lam * images + (1.0 - lam) * images[idx]
        return mixed, labels, labels[idx], lam
    if cutmix_alpha > 0:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        H = images.size(-2)
        W = images.size(-1)
        cut_w = int(W * math.sqrt(1.0 - lam))
        cut_h = int(H * math.sqrt(1.0 - lam))
        cx = int(np.random.randint(W))
        cy = int(np.random.randint(H))
        x1 = max(cx - cut_w // 2, 0)
        x2 = min(cx + cut_w // 2, W)
        y1 = max(cy - cut_h // 2, 0)
        y2 = min(cy + cut_h // 2, H)
        mixed = images.clone()
        # Same box across (T, C) dims.
        mixed[..., y1:y2, x1:x2] = images[idx][..., y1:y2, x1:x2]
        lam_eff = 1.0 - ((x2 - x1) * (y2 - y1) / float(W * H))
        return mixed, labels, labels[idx], lam_eff
    return images, labels, labels, 1.0


# --------------------------------------------------------------------------
# EMA wrapper
# --------------------------------------------------------------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            sv = self.shadow[k]
            if v.dtype.is_floating_point:
                sv.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                sv.copy_(v)

    def state_dict(self) -> dict:
        return self.shadow


# --------------------------------------------------------------------------
# Soft cross-entropy with two targets (labels_a, labels_b, lam) + label smoothing.
# --------------------------------------------------------------------------
class SoftCE(nn.Module):
    def __init__(self, num_classes: int, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.K = num_classes
        self.eps = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        labels_a: torch.Tensor,
        labels_b: torch.Tensor,
        lam: float,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        if self.eps > 0:
            on, off = 1.0 - self.eps, self.eps / self.K
            t_a = torch.full_like(log_probs, off).scatter_(
                1, labels_a.unsqueeze(1), on + off
            )
            t_b = torch.full_like(log_probs, off).scatter_(
                1, labels_b.unsqueeze(1), on + off
            )
            target = lam * t_a + (1 - lam) * t_b
            return -(target * log_probs).sum(dim=-1).mean()
        loss_a = F.nll_loss(log_probs, labels_a)
        loss_b = F.nll_loss(log_probs, labels_b)
        return lam * loss_a + (1 - lam) * loss_b


# --------------------------------------------------------------------------
# LR schedule: cosine with linear warmup
# --------------------------------------------------------------------------
def make_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# --------------------------------------------------------------------------
# Eval (HFlip-TTA optional)
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    tta_flip: bool = False,
) -> Tuple[float, float, torch.Tensor]:
    model.eval()
    all_probs = []
    all_labels = []
    for video_batch, labels in loader:
        video_batch = video_batch.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(video_batch).float()
                if tta_flip:
                    logits_f = model(torch.flip(video_batch, dims=[-1])).float()
        else:
            logits = model(video_batch)
            if tta_flip:
                logits_f = model(torch.flip(video_batch, dims=[-1]))
        if tta_flip:
            probs = 0.5 * (F.softmax(logits, dim=-1) + F.softmax(logits_f, dim=-1))
        else:
            probs = F.softmax(logits, dim=-1)
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())
    probs = torch.cat(all_probs, dim=0)
    labels = torch.cat(all_labels, dim=0)
    top1 = (probs.argmax(dim=1) == labels).float().mean().item()
    _, top5_idx = probs.topk(5, dim=1)
    top5 = top5_idx.eq(labels.view(-1, 1)).any(dim=1).float().mean().item()
    return top1, top5, probs


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--temporal", default="lstm",
                    choices=["mean", "lstm", "bilstm", "transformer", "tconv"])
    ap.add_argument("--lstm-hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--num-frames", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=5.0)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--mixup-alpha", type=float, default=0.2)
    ap.add_argument("--cutmix-alpha", type=float, default=1.0)
    ap.add_argument("--mix-prob", type=float, default=1.0,
                    help="Probability that mixing (mixup or cutmix) is applied per batch.")
    ap.add_argument("--rand-augment-magnitude", type=int, default=9)
    ap.add_argument("--rand-augment-ops", type=int, default=2)
    ap.add_argument("--cj-strength", type=float, default=0.3)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-cache", default=None,
                    help="Optional path to save HFlip-TTA val probs at the end.")
    ap.add_argument("--zip-path", default="frames.zip")
    ap.add_argument("--train-csv", default="kaggle_data/train_video_labels.csv")
    ap.add_argument("--val-csv", default="kaggle_data/val_video_labels.csv")
    ap.add_argument("--num-classes", type=int, default=33)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--log-json", default=None)
    ap.add_argument("--include-val-in-train", action="store_true", help="Concat val/ samples to train (full-data refit). Requires train CSV to include both train+val rows.")
    ap.add_argument("--init-from", default=None, help="Path to ckpt to warm-start model + ema from (no optimizer state).")
    ap.add_argument("--patience", type=int, default=0, help="Early stop if no EMA val_top1 improvement for N consecutive evals (0 = disabled).")
    ap.add_argument("--min-epochs", type=int, default=0, help="Minimum epochs before early-stop can trigger.")
    ap.add_argument("--min-delta", type=float, default=0.001, help="Minimum improvement threshold for early stop (default 0.001 = +0.1 pp).")
    ap.add_argument("--max-train-samples", type=int, default=None,
                    help="For smoke tests; cap the train set.")
    return ap.parse_args()


def main():
    args = parse_args()
    print(json.dumps(vars(args), indent=2), flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = not args.no_amp and device.type == "cuda"

    zip_path = str(Path(args.zip_path).resolve())
    train_csv = Path(args.train_csv).resolve()
    val_csv = Path(args.val_csv).resolve()

    print("Collecting samples...", flush=True)
    train_samples = collect_samples_from_csv(Path(zip_path), "train", train_csv)
    if args.include_val_in_train:
        extra = collect_samples_from_csv(Path(zip_path), "val", train_csv)
        print(f"[full-data] added {len(extra)} val samples to train; total train = {len(train_samples)+len(extra)}", flush=True)
        train_samples = train_samples + extra
    val_samples = collect_samples_from_csv(Path(zip_path), "val", val_csv)
    if args.max_train_samples:
        train_samples = train_samples[: args.max_train_samples]
    print(f"  train={len(train_samples)}  val={len(val_samples)}", flush=True)

    train_ds = ClipAugDataset(
        zip_path=zip_path,
        samples=train_samples,
        num_frames=args.num_frames,
        image_size=args.image_size,
        is_training=True,
        rand_augment_magnitude=args.rand_augment_magnitude,
        rand_augment_n=args.rand_augment_ops,
        cj_strength=args.cj_strength,
    )
    val_ds = ClipAugDataset(
        zip_path=zip_path,
        samples=val_samples,
        num_frames=args.num_frames,
        image_size=args.image_size,
        is_training=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(args.batch_size, 32),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    print(f"Building TimmBackbone({args.backbone}, pretrained=False, temporal={args.temporal})", flush=True)
    model = TimmBackbone(
        backbone_name=args.backbone,
        num_classes=args.num_classes,
        pretrained=False,           # Track A — locked.
        temporal=args.temporal,
        lstm_hidden_size=args.lstm_hidden,
        dropout=args.dropout,
        num_frames=args.num_frames,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  total params: {n_params/1e6:.2f} M", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))
    scheduler = make_scheduler(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    loss_fn = SoftCE(args.num_classes, label_smoothing=args.label_smoothing)

    ema = EMA(model, decay=args.ema_decay)
    if args.init_from:
        payload = torch.load(args.init_from, map_location=device, weights_only=False)
        _sd = payload['model_state_dict']
        _model_sd = model.state_dict()
        _filtered = {k: v for k, v in _sd.items() if k in _model_sd and v.shape == _model_sd[k].shape}
        _skipped = [k for k in _sd if k not in _filtered]
        missing, unexpected = model.load_state_dict(_filtered, strict=False)
        print(f'  [init-from] loaded={len(_filtered)} skipped_shape={len(_skipped)} missing={len(missing)} unexpected={len(unexpected)}', flush=True)
        if 'ema_state_dict' in payload:
            for k, v in payload['ema_state_dict'].items():
                if k in ema.shadow and ema.shadow[k].shape == v.shape:
                    ema.shadow[k].copy_(v.to(ema.shadow[k].device))
        print(f'>>> Warm-started from {args.init_from} (model + ema loaded; optimizer fresh)', flush=True)
    ema_eval = TimmBackbone(
        backbone_name=args.backbone,
        num_classes=args.num_classes,
        pretrained=False,
        temporal=args.temporal,
        lstm_hidden_size=args.lstm_hidden,
        dropout=args.dropout,
        num_frames=args.num_frames,
    ).to(device)

    history = []
    best_top1 = 0.0
    best_epoch = -1
    evals_since_improve = 0
    ckpt_path = Path(args.ckpt).resolve()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_json) if args.log_json else None

    t_train_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        running_top1 = 0
        running_n = 0
        for step, (video_batch, labels) in enumerate(train_loader):
            video_batch = video_batch.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            mixed, lab_a, lab_b, lam = mixup_cutmix(
                video_batch, labels,
                mixup_alpha=args.mixup_alpha,
                cutmix_alpha=args.cutmix_alpha,
                p_mix=args.mix_prob,
            )
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(mixed)
                    loss = loss_fn(logits, lab_a, lab_b, lam)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(mixed)
                loss = loss_fn(logits, lab_a, lab_b, lam)
                loss.backward()
                optimizer.step()
            scheduler.step()
            ema.update(model)
            with torch.no_grad():
                running_loss += float(loss.detach().item()) * labels.size(0)
                running_top1 += int(
                    (logits.detach().argmax(dim=1) == labels).sum().item()
                )
                running_n += labels.size(0)

        train_loss = running_loss / max(running_n, 1)
        train_top1 = running_top1 / max(running_n, 1)
        epoch_secs = time.time() - t0

        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            ema_eval.load_state_dict(ema.state_dict())
            ema_top1, ema_top5, _ = evaluate(
                ema_eval, val_loader, device, use_amp=use_amp, tta_flip=False
            )
            raw_top1, raw_top5, _ = evaluate(
                model, val_loader, device, use_amp=use_amp, tta_flip=False
            )
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Ep {epoch+1:3d}/{args.epochs} | lr {cur_lr:.2e} | "
                f"train loss {train_loss:.4f} acc {train_top1:.4f} | "
                f"raw val_top1 {raw_top1:.4f}/top5 {raw_top5:.4f} | "
                f"EMA val_top1 {ema_top1:.4f}/top5 {ema_top5:.4f} | "
                f"{epoch_secs:.1f}s",
                flush=True,
            )
            history.append({
                "epoch": epoch + 1, "lr": cur_lr,
                "train_loss": train_loss, "train_top1": train_top1,
                "raw_top1": raw_top1, "raw_top5": raw_top5,
                "ema_top1": ema_top1, "ema_top5": ema_top5,
                "epoch_secs": epoch_secs,
            })
            improved = ema_top1 > best_top1 + args.min_delta
            if ema_top1 > best_top1:
                best_top1 = ema_top1
                best_epoch = epoch + 1
                evals_since_improve = 0 if improved else evals_since_improve + 1
                payload = {
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema.state_dict(),
                    "model_name": "timm_backbone",
                    "backbone_name": args.backbone,
                    "temporal": args.temporal,
                    "lstm_hidden_size": args.lstm_hidden,
                    "dropout": args.dropout,
                    "num_classes": args.num_classes,
                    "num_frames": args.num_frames,
                    "image_size": args.image_size,
                    "pretrained": False,
                    "best_ema_top1": best_top1,
                    "best_epoch": best_epoch,
                    "args": vars(args),
                }
                torch.save(payload, ckpt_path)
                print(f"  Saved best EMA ckpt -> {ckpt_path} (top1={best_top1:.4f})", flush=True)
            else:
                evals_since_improve += 1
            if args.patience > 0 and epoch + 1 >= args.min_epochs and evals_since_improve >= args.patience:
                print(f"  Early stop: no EMA improvement >{args.min_delta} for {evals_since_improve} evals (best {best_top1:.4f} @ ep {best_epoch}, current ep {epoch+1}).", flush=True)
                break
        else:
            print(
                f"Ep {epoch+1:3d}/{args.epochs} | "
                f"train loss {train_loss:.4f} acc {train_top1:.4f} | "
                f"{epoch_secs:.1f}s",
                flush=True,
            )

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps({
                "args": vars(args),
                "history": history,
                "best_ema_top1": best_top1,
                "best_epoch": best_epoch,
            }, indent=2))

    total_secs = time.time() - t_train_start
    print(f"Done. Best EMA val_top1={best_top1:.4f} at epoch {best_epoch}. Total {total_secs/60:.1f} min.", flush=True)

    # --- Final HFlip-TTA cache ---
    if args.val_cache:
        print("Loading best EMA ckpt for HFlip-TTA caching...", flush=True)
        payload = torch.load(ckpt_path, map_location=device)
        ema_eval.load_state_dict(payload["ema_state_dict"])
        ema_top1_tta, ema_top5_tta, probs = evaluate(
            ema_eval, val_loader, device, use_amp=use_amp, tta_flip=True
        )
        print(f"HFlip-TTA: top1={ema_top1_tta:.4f} top5={ema_top5_tta:.4f}", flush=True)
        cache_path = Path(args.val_cache).resolve()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "probs": probs.float(),
            "ckpt": str(ckpt_path),
            "model_name": "timm_backbone",
            "backbone_name": args.backbone,
            "image_size": args.image_size,
            "num_frames": args.num_frames,
            "tta": "hflip",
            "ema_top1_tta": ema_top1_tta,
            "ema_top5_tta": ema_top5_tta,
            "best_ema_top1_no_tta": best_top1,
        }, cache_path)
        print(f"Wrote {cache_path}", flush=True)


if __name__ == "__main__":
    main()
