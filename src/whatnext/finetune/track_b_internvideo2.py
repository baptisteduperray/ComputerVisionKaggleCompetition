"""Track B InternVideo2-1B SSv2 full fine-tune with DUAL-ZIP support.

Same recipe as the best single InternVideo2 fine-tune but:
  - --train-zip = rich zip (avg 18 frames/video, stratified-random sampling)
  - --eval-zip = frames.zip (4 frames, official, matches test inference)

Mode A: --train-num-frames 4 (DEFAULT) -> 4 frames stratified random from 18 avail
                                          (~4-17x effective dataset via temporal aug)
Mode B: --train-num-frames 8 -> 8 frames stratified random
                              (matches model's native 8-frame input, no FrameAdapt wrap needed at train)

Architecture: InternVideo2-Stage1-1B-224p-f8-SthSth, 174-class head -> 33 swap.

The InternVideo2 model code is loaded from a cloned single_modality repo; point
--internvideo2-repo (or WHN_INTERNVIDEO2_REPO) at
".../InternVideo/InternVideo2/single_modality".

Example:
    python -m whatnext.finetune.track_b_internvideo2 \
        --internvideo2-repo /path/to/InternVideo/InternVideo2/single_modality \
        --ckpt-init /path/to/internvideo2/1B_ft_ssv2_f8.pth \
        --ckpt out/track_b_iv2.pt \
        --train-zip /path/to/bdp_full.zip --eval-zip frames.zip \
        --train-num-frames 4 --aug strong
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from whatnext.data.zip_dataset import collect_samples_from_csv

import io
import zipfile
import random
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _add_internvideo2_repo_to_path(internvideo2_repo):
    """Insert the cloned InternVideo2 single_modality repo onto sys.path so its
    `models.internvideo2_ap` module becomes importable. Reads from the
    --internvideo2-repo arg / WHN_INTERNVIDEO2_REPO env var."""
    if internvideo2_repo:
        repo_path = str(Path(internvideo2_repo).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)


class ClipAugDataset(Dataset):
    """Clip-coherent aug; stratified random temporal sampling (train) or center (eval).
    Same recipe that gives strong val on the dual-zip InternVideo2 trainer."""
    def __init__(self, zip_path, samples, num_frames, image_size, is_training,
                 hflip_p=0.5, blur_p=0.3, cj_p=0.5, cj_strength=0.15):
        self.zip_path = zip_path
        self.samples = samples
        self.num_frames = num_frames
        self.image_size = image_size
        self.is_training = is_training
        self.hflip_p = hflip_p
        self.blur_p = blur_p
        self.cj_p = cj_p
        self.cj_strength = cj_strength
        self._zfile = None
        self.norm = T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))

    def _zf(self):
        if self._zfile is None:
            self._zfile = zipfile.ZipFile(self.zip_path, "r")
        return self._zfile

    def _pick(self, n_avail):
        """Normalize-to-16-then-stratified sampling (recipe v2).
        Step 1: 16 uniformly-spaced candidates from n_avail (covers 0% to 100% of available).
        Step 2: stratified-sample num_frames from 16 (bins of 16/num_frames each)."""
        K_CAND = 16
        if n_avail >= K_CAND:
            step = n_avail / K_CAND
            candidates = [int(i * step + step / 2) for i in range(K_CAND)]
        else:
            candidates = list(range(n_avail)) + [n_avail - 1] * (K_CAND - n_avail)
        bin_size = K_CAND // self.num_frames
        if self.is_training:
            return [candidates[i * bin_size + random.randint(0, bin_size - 1)] for i in range(self.num_frames)]
        return [candidates[i * bin_size + bin_size // 2] for i in range(self.num_frames)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        _name, label, frame_paths = self.samples[idx]
        zf = self._zf()
        idxs = self._pick(len(frame_paths))
        pil = [Image.open(io.BytesIO(zf.open(frame_paths[i], "r").read())).convert("RGB") for i in idxs]
        if self.is_training:
            do_flip = random.random() < self.hflip_p
            if do_flip:
                if label == 18: label = 19
                elif label == 19: label = 18
            do_blur = random.random() < self.blur_p
            blur_sigma = random.uniform(0.1, 1.5) if do_blur else 0.0
            do_cj = random.random() < self.cj_p
            if do_cj:
                cj = T.ColorJitter(brightness=self.cj_strength, contrast=self.cj_strength,
                                   saturation=self.cj_strength, hue=min(0.03, self.cj_strength / 5))
                (fn_idx, b, c, s, hh) = cj.get_params(cj.brightness, cj.contrast, cj.saturation, cj.hue)
            out = []
            for img in pil:
                img = TF.resize(img, [self.image_size, self.image_size])
                if do_flip: img = TF.hflip(img)
                if do_blur: img = TF.gaussian_blur(img, kernel_size=5, sigma=blur_sigma)
                if do_cj:
                    for op in fn_idx:
                        if op == 0 and b is not None: img = TF.adjust_brightness(img, b)
                        elif op == 1 and c is not None: img = TF.adjust_contrast(img, c)
                        elif op == 2 and s is not None: img = TF.adjust_saturation(img, s)
                        elif op == 3 and hh is not None: img = TF.adjust_hue(img, hh)
                out.append(self.norm(TF.to_tensor(img)))
        else:
            out = [self.norm(TF.to_tensor(TF.resize(img, [self.image_size, self.image_size]))) for img in pil]
        return torch.stack(out, dim=0), label


class FrameAdaptWrapper(nn.Module):
    """Adapts arbitrary input frame count to the model's native 8 frames via repeat_interleave."""
    def __init__(self, base, native_frames=8):
        super().__init__()
        self.base = base
        self.native_frames = native_frames

    def forward(self, x):
        # x: (B, T, C, H, W)
        if x.dim() == 5 and x.shape[1] != self.native_frames:
            t_in = x.shape[1]
            rep = self.native_frames // t_in
            if rep * t_in == self.native_frames:
                x = x.repeat_interleave(rep, dim=1)
            else:
                # Fallback: trilinear interpolate temporal axis
                xperm = x.permute(0, 2, 1, 3, 4)
                xperm = F.interpolate(xperm, size=(self.native_frames, x.shape[3], x.shape[4]),
                                      mode="trilinear", align_corners=False)
                x = xperm.permute(0, 2, 1, 3, 4)
        x = x.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W) expected by InternVideo2
        return self.base(x)


def build_model(num_classes, ckpt_init, freeze_backbone=False, checkpoint_num=40,
                internvideo2_repo=None):
    _add_internvideo2_repo_to_path(internvideo2_repo)
    from models.internvideo2_ap import InternVideo2  # type: ignore
    base = InternVideo2(
        embed_dim=1408, num_heads=16, mlp_ratio=4.3637, depth=40,
        num_frames=8, tubelet_size=1,
        use_flash_attn=False, use_fused_rmsnorm=False, use_fused_mlp=False,
        num_classes=174, qk_normalization=True,
        use_checkpoint=(checkpoint_num > 0), checkpoint_num=checkpoint_num,
    )
    state = torch.load(ckpt_init, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "module" in state:
        sd = state["module"]
        missing, unexpected = base.load_state_dict(sd, strict=False)
        print(f"[track_b_iv2] init load (SSv2): missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
        in_dim = base.head.in_features
        base.head = nn.Linear(in_dim, num_classes)
        nn.init.trunc_normal_(base.head.weight, std=0.02)
        nn.init.zeros_(base.head.bias)
    else:
        in_dim = base.head.in_features
        base.head = nn.Linear(in_dim, num_classes)
        sd = state.get("model_state_dict") or state.get("model") or state
        sd = {(k[5:] if k.startswith("base.") else k): v for k, v in sd.items()}
        missing, unexpected = base.load_state_dict(sd, strict=False)
        print(f"[track_b_iv2] init load (warm): missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    if freeze_backbone:
        for p in base.parameters():
            p.requires_grad = False
        for p in base.head.parameters():
            p.requires_grad = True
    return FrameAdaptWrapper(base, native_frames=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--internvideo2-repo", default=os.environ.get("WHN_INTERNVIDEO2_REPO"),
                    help="Path to cloned InternVideo2 single_modality repo (provides models.internvideo2_ap). "
                         "Defaults to $WHN_INTERNVIDEO2_REPO.")
    ap.add_argument("--ckpt-init", required=True, help="Path to InternVideo2 init weights")
    ap.add_argument("--ckpt", required=True)
    # Dual-zip configuration
    ap.add_argument("--train-zip", default="bdp_full.zip")
    ap.add_argument("--eval-zip", default="frames.zip")
    ap.add_argument("--train-num-frames", type=int, default=4, help="4 (Mode A) or 8 (Mode B native)")
    ap.add_argument("--eval-num-frames", type=int, default=4)
    # Training hparams
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=0.5)
    ap.add_argument("--lr-floor", type=float, default=1e-7)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--num-classes", type=int, default=33)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--train-csv", default="kaggle_data/train_video_labels.csv")
    ap.add_argument("--val-csv", default="kaggle_data/val_video_labels.csv")
    ap.add_argument("--log-json", default=None)
    ap.add_argument("--checkpoint-num", type=int, default=40)
    ap.add_argument("--include-val-in-train", action="store_true")
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--save-every-steps", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--head-lr-mult", type=float, default=30.0)
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--aug", default="strong", choices=["none", "weak", "strong"])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Train samples from rich zip
    train_samples = collect_samples_from_csv(args.train_zip, "train", Path(args.train_csv).resolve())
    if args.include_val_in_train:
        extra = collect_samples_from_csv(args.train_zip, "val", Path(args.val_csv).resolve())
        train_samples = train_samples + extra
        print(f"[full-data] added val samples from train-zip; total = {len(train_samples)}", flush=True)
    val_samples = collect_samples_from_csv(args.eval_zip, "val", Path(args.val_csv).resolve())
    if args.max_train_samples and args.max_train_samples < len(train_samples):
        rng = random.Random(args.seed)
        train_samples = rng.sample(train_samples, args.max_train_samples)
        print(f"[track_b_iv2] subsampled train to {len(train_samples)}", flush=True)
    print(f"train={len(train_samples)} (from {args.train_zip}) val={len(val_samples)} (from {args.eval_zip})", flush=True)

    if args.aug == "strong":
        hflip_p, blur_p, cj_p, cj_str = 0.5, 0.3, 0.5, 0.15
    elif args.aug == "weak":
        hflip_p, blur_p, cj_p, cj_str = 0.5, 0.0, 0.0, 0.0
    else:
        hflip_p, blur_p, cj_p, cj_str = 0.0, 0.0, 0.0, 0.0
    print(f"[track_b_iv2] aug={args.aug}", flush=True)

    train_ds = ClipAugDataset(args.train_zip, train_samples, args.train_num_frames, args.image_size,
                              is_training=True, hflip_p=hflip_p, blur_p=blur_p, cj_p=cj_p, cj_strength=cj_str)
    val_ds = ClipAugDataset(args.eval_zip, val_samples, args.eval_num_frames, args.image_size, is_training=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(num_classes=args.num_classes, ckpt_init=args.ckpt_init,
                        checkpoint_num=args.checkpoint_num, freeze_backbone=args.freeze_backbone,
                        internvideo2_repo=args.internvideo2_repo).to(device)
    model = model.to(torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params: {n_params/1e9:.2f}B trainable: {n_trainable/1e6:.2f}M", flush=True)

    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if "head" in name: head_params.append(p)
        else: backbone_params.append(p)
    head_lr = args.lr * args.head_lr_mult
    print(f"opt: bb_lr={args.lr:.2e} ({len(backbone_params)}) head_lr={head_lr:.2e} ({len(head_params)})", flush=True)
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr},
        {"params": head_params, "lr": head_lr},
    ], weight_decay=args.weight_decay)

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = int(args.warmup_epochs * len(train_loader) / args.grad_accum)

    lr_floor_factor = args.lr_floor / args.lr
    def lr_lambda(step):
        if step < warmup_steps: return float(step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        factor = 0.5 * (1 + torch.cos(torch.tensor(prog * 3.14159265)).item())
        return max(factor, lr_floor_factor)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history = []

    @torch.no_grad()
    def evaluate(loader):
        model.eval(); correct = 0; total = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True).to(torch.bfloat16)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            correct += (logits.argmax(-1) == yb).sum().item()
            total += yb.numel()
        model.train()
        return correct / total

    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    model.train()
    global_step = 0
    for epoch in range(args.epochs):
        t0 = time.time(); running_loss = 0.0; running_n = 0
        optimizer.zero_grad()
        for i, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device, non_blocking=True).to(torch.bfloat16)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing) / args.grad_accum
            loss.backward()
            running_loss += loss.item() * args.grad_accum * yb.numel()
            running_n += yb.numel()
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
                global_step += 1
                if global_step % args.log_every == 0:
                    print(f"  ep{epoch+1} st {i+1}/{len(train_loader)} | loss {running_loss/max(1,running_n):.4f} lr {scheduler.get_last_lr()[0]:.2e}", flush=True)
                if global_step % args.save_every_steps == 0:
                    torch.save({"model_state_dict": model.state_dict(), "num_classes": args.num_classes,
                                "image_size": args.image_size, "num_frames": args.train_num_frames,
                                "global_step": global_step, "epoch": epoch+1,
                                "train_zip": args.train_zip, "eval_zip": args.eval_zip}, args.ckpt)
                    print(f"  [save] {args.ckpt}", flush=True)
        val_acc = evaluate(val_loader)
        elapsed = time.time() - t0
        print(f"Ep {epoch+1}/{args.epochs} | loss {running_loss/max(1,running_n):.4f} | val_acc {val_acc:.4f} | {elapsed:.1f}s", flush=True)
        history.append({"epoch": epoch+1, "train_loss": running_loss/max(1,running_n), "val_acc": val_acc, "epoch_secs": elapsed})
        ep_ckpt = str(Path(args.ckpt).with_suffix("")) + f".ep{epoch+1}.pt"
        torch.save({"model_state_dict": model.state_dict(), "num_classes": args.num_classes,
                    "image_size": args.image_size, "num_frames": args.train_num_frames,
                    "epoch": epoch+1, "val_acc": val_acc,
                    "train_zip": args.train_zip, "eval_zip": args.eval_zip}, ep_ckpt)
        if args.log_json:
            with open(args.log_json, "w") as f: json.dump({"history": history}, f, indent=2)

    torch.save({"model_state_dict": model.state_dict(), "num_classes": args.num_classes,
                "image_size": args.image_size, "num_frames": args.train_num_frames,
                "train_zip": args.train_zip, "eval_zip": args.eval_zip}, args.ckpt)
    print(f"Saved {args.ckpt}", flush=True)


if __name__ == "__main__":
    main()
