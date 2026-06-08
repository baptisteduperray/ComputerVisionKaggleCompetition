"""Track B V-JEPA-2 ViT-L SSv2 fine-tune with DUAL-ZIP support (train rich, eval matches test).

Strategy:
  - --train-zip  -> rich training zip (e.g. avg 18 frames/video, range 4-68)
                   stratified-random sampling at each step => temporal aug + 4-17x effective dataset
  - --eval-zip   -> frames.zip (4-5 frames/video, official)
                   deterministic center-sampling, matches inference distribution
  - Model: VJEPA2Wrapper from whatnext.models.foundation (trilinear upsample 4->16 internally)

Reuses the ClipAugDataset pattern with clip-coherent aug + label-swap 18<->19.

Mode A: --train-num-frames 4 (DEFAULT, safe, no train/test mismatch)
Mode B: --train-num-frames 16 (more powerful: backbone sees REAL motion, but train/test mismatch)

Example:
  python -m whatnext.finetune.track_b_vjepa2 \
      --ckpt runs/track_b_vjepa2/m.pt \
      --train-zip data/bdp_full.zip --eval-zip frames.zip \
      --train-num-frames 4 --eval-num-frames 4 --epochs 1
"""
from __future__ import annotations
import argparse, io, json, random, time, zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from whatnext.data.zip_dataset import collect_samples_from_csv
from whatnext.models.foundation import VJEPA2Wrapper


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ClipAugDataset(Dataset):
    """Reads frames from a zip; samples N frames per video (stratified random in train,
    deterministic centered in eval) and applies clip-coherent augmentations."""
    def __init__(self, zip_path, samples, num_frames, image_size, is_training,
                 hflip_p=0.5, blur_p=0.3, cj_p=0.5, cj_strength=0.15):
        self.zip_path = zip_path; self.samples = samples
        self.num_frames = num_frames; self.image_size = image_size
        self.is_training = is_training
        self.hflip_p = hflip_p; self.blur_p = blur_p; self.cj_p = cj_p; self.cj_strength = cj_strength
        self._zfile = None
        self.norm = T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))

    def _zf(self):
        if self._zfile is None:
            self._zfile = zipfile.ZipFile(self.zip_path, "r")
        return self._zfile

    def _pick(self, n_avail):
        """Normalize-to-16-then-stratified sampling.
        Step 1: pick 16 uniformly-spaced candidate frames from n_avail (covers 0% to 100%).
        Step 2: stratified-sample num_frames from those 16 (bins of 16/num_frames each).
        Guarantees: 1 frame from each quarter of available range. Controlled variance per video."""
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

    def __len__(self): return len(self.samples)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-id", default="facebook/vjepa2-vitl-fpc16-256-ssv2")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--init-from-ckpt", default=None, help="Resume from a previous .pt")
    # Dual-zip configuration
    ap.add_argument("--train-zip", default="data/bdp_full.zip", help="Rich training data (avg 18 frames/video)")
    ap.add_argument("--eval-zip", default="frames.zip", help="Eval/test data (4 official frames matches inference)")
    ap.add_argument("--train-num-frames", type=int, default=4, help="Mode A=4 (safe), Mode B=16 (powerful)")
    ap.add_argument("--eval-num-frames", type=int, default=4, help="Should match test inference")
    # Training hparams
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head-lr-mult", type=float, default=30.0)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=0.3)
    ap.add_argument("--lr-floor", type=float, default=1e-7, help="Floor for cosine LR (avoids LR going to exact 0)")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--num-classes", type=int, default=33)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--temporal-length", type=int, default=16, help="Model native temporal length (V-JEPA-2 = 16)")
    ap.add_argument("--spatial-size", type=int, default=256, help="Model native spatial size (V-JEPA-2 = 256)")
    ap.add_argument("--include-val-in-train", action="store_true", help="Anti-overfit recipe: full data x 1 epoch")
    ap.add_argument("--train-csv", default="kaggle_data/train_video_labels.csv")
    ap.add_argument("--val-csv", default="kaggle_data/val_video_labels.csv")
    ap.add_argument("--log-json", default=None)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every-steps", type=int, default=2000)
    args = ap.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Train samples from rich zip
    train_samples = collect_samples_from_csv(args.train_zip, "train", Path(args.train_csv).resolve())
    if args.include_val_in_train:
        # Also include val samples (from RICH zip) for full-data training
        extra = collect_samples_from_csv(args.train_zip, "val", Path(args.val_csv).resolve())
        train_samples = train_samples + extra
        print(f"[fulldata] train={len(train_samples)} (with val included from train-zip)", flush=True)

    # Eval samples from eval zip (matches test distribution)
    val_samples = collect_samples_from_csv(args.eval_zip, "val", Path(args.val_csv).resolve())
    print(f"Loaded train={len(train_samples)} (from {args.train_zip}) val={len(val_samples)} (from {args.eval_zip})", flush=True)

    train_ds = ClipAugDataset(args.train_zip, train_samples, args.train_num_frames, args.image_size, is_training=True)
    val_ds = ClipAugDataset(args.eval_zip, val_samples, args.eval_num_frames, args.image_size, is_training=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # Build V-JEPA-2 (uses trilinear upsample internally for variable input size)
    model = VJEPA2Wrapper(
        hf_name=args.hf_id, num_classes=args.num_classes, pretrained=True,
        temporal_length=args.temporal_length, spatial_size=args.spatial_size,
    ).to(device)
    model = model.to(torch.bfloat16)
    if args.init_from_ckpt:
        sd = torch.load(args.init_from_ckpt, map_location=device, weights_only=False)
        sd = sd.get("model_state_dict", sd)
        miss, unex = model.load_state_dict(sd, strict=False)
        print(f"[init] from {args.init_from_ckpt}: missing={len(miss)} unexpected={len(unex)}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params: {n_params/1e6:.1f}M trainable: {n_train/1e6:.1f}M", flush=True)

    head_p, bb_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        (head_p if "classifier" in name else bb_p).append(p)
    print(f"opt: bb_lr={args.lr:.2e} ({len(bb_p)}) head_lr={args.lr*args.head_lr_mult:.2e} ({len(head_p)})", flush=True)
    opt = torch.optim.AdamW([
        {"params": bb_p, "lr": args.lr},
        {"params": head_p, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=args.weight_decay)

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup = int(args.warmup_epochs * len(train_loader) / args.grad_accum)
    lr_floor_factor = args.lr_floor / args.lr
    def lr_lambda(step):
        if step < warmup: return float(step + 1) / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        factor = 0.5 * (1 + torch.cos(torch.tensor(prog * 3.14159265)).item())
        return max(factor, lr_floor_factor)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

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
    history = []
    model.train()
    global_step = 0
    for ep in range(args.epochs):
        t0 = time.time(); running_loss = 0.0; running_n = 0
        opt.zero_grad()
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
                opt.step(); sched.step(); opt.zero_grad()
                global_step += 1
                if global_step % args.log_every == 0:
                    print(f"  ep{ep+1} st {i+1}/{len(train_loader)} | loss {running_loss/max(1,running_n):.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
                if global_step % args.save_every_steps == 0:
                    torch.save({"model_state_dict": model.state_dict(), "num_classes": args.num_classes,
                                "image_size": args.image_size, "num_frames": args.train_num_frames,
                                "hf_id": args.hf_id, "global_step": global_step, "train_zip": args.train_zip,
                                "eval_zip": args.eval_zip}, args.ckpt)
                    print(f"  [save] {args.ckpt}", flush=True)
        val_acc = evaluate(val_loader)
        elapsed = time.time() - t0
        print(f"Ep {ep+1}/{args.epochs} | loss {running_loss/max(1,running_n):.4f} | val_acc {val_acc:.4f} | {elapsed:.1f}s", flush=True)
        history.append({"epoch": ep+1, "train_loss": running_loss/max(1,running_n), "val_acc": val_acc, "epoch_secs": elapsed})
        ep_ckpt = str(Path(args.ckpt).with_suffix("")) + f".ep{ep+1}.pt"
        torch.save({"model_state_dict": model.state_dict(), "num_classes": args.num_classes,
                    "image_size": args.image_size, "num_frames": args.train_num_frames,
                    "hf_id": args.hf_id, "epoch": ep+1, "val_acc": val_acc,
                    "train_zip": args.train_zip, "eval_zip": args.eval_zip}, ep_ckpt)
        if args.log_json:
            with open(args.log_json, "w") as f: json.dump({"history": history}, f, indent=2)

    torch.save({"model_state_dict": model.state_dict(), "num_classes": args.num_classes,
                "image_size": args.image_size, "num_frames": args.train_num_frames,
                "hf_id": args.hf_id, "train_zip": args.train_zip, "eval_zip": args.eval_zip}, args.ckpt)
    print(f"Saved {args.ckpt}", flush=True)


if __name__ == "__main__":
    main()
