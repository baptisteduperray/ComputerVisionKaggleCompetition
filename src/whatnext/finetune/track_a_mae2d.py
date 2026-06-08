"""m4a + PDH 6-pair + Multi-Clip Consistency finetune (our full Track A recipe).

vs m4a_finetune.py :
  - Replace binary pair_dir with PDH 6-pair (MLP on cat[ci, cj, cj-ci, ci+cj])
  - Add Multi-Clip Consistency : 2 augmented views per video, symmetric KL
  - Drop binary pair_dir (PDH is the temporal direction signal instead)

Recipe weights (from TRACK_A_STRONG_RECIPE.md):
  ce + 0.3 * pdh + 0.2 * mc_kl

CLI:
    .venv/bin/python -m whatnext.finetune.track_a_mae2d \\
        --mae-ckpt ckpts/m4a_mae_b_best.pt \\
        --ckpt-out /tmp/m4d/m4d_ft_live.pt ...
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.optim.swa_utils import AveragedModel

from whatnext.models.mae2d_vitb import M4AClassifier, STViTBackbone
from whatnext.finetune._loops import make_lr, evaluate
from whatnext.data.zip_dataset import collect_samples_from_csv
from whatnext.data.clip_transforms import M4AClipDataset


MAE_MEAN = (0.5, 0.5, 0.5)
MAE_STD = (0.5, 0.5, 0.5)


# ----------------------------- PDH 6-pair head -----------------------------

class PDH6PairHead(nn.Module):
    """Pair Direction Head (6 ordered pairs MLP). Predicts class from
    pair features cat[ci, cj, cj-ci, ci+cj] for all i<j in T=4 frames.

    Reads: per_frame_cls (B, T, D)
    Output: (B, num_classes) — averaged over the 6 pairs
    """

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 768,
                 num_classes: int = 33):
        super().__init__()
        self.fc1 = nn.Linear(4 * embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        nn.init.zeros_(self.fc2.weight)  # step-0 logits = 0
        nn.init.zeros_(self.fc2.bias)

    def forward(self, per_frame_cls: torch.Tensor) -> torch.Tensor:
        B, T, D = per_frame_cls.shape
        feats = []
        for i in range(T):
            for j in range(i + 1, T):
                ci, cj = per_frame_cls[:, i], per_frame_cls[:, j]
                feats.append(torch.cat([ci, cj, cj - ci, ci + cj], dim=-1))
        x = torch.stack(feats, dim=1)  # (B, 6, 4D)
        logits = self.fc2(F.gelu(self.fc1(x)))  # (B, 6, K)
        return logits.mean(dim=1)  # (B, K)


# ----------------------------- M4D classifier (with PDH) -----------------------------

class M4DClassifier(nn.Module):
    """m4a backbone + Perceiver head + classifier + PDH 6-pair aux.

    Forward returns (logits, feat, per_frame_cls) so PDH can read CLS tokens.
    """

    def __init__(
        self,
        num_classes: int = 33,
        embed_dim: int = 768,
        num_st_layers: int = 6,
        num_queries: int = 16,
        num_perceiver_layers: int = 4,
        num_cross_attn: int = 2,
        head_dropout: float = 0.30,
        head_drop_path_max: float = 0.10,
        backbone_drop_path_max: float = 0.30,
        pdh_hidden: int = 768,
    ):
        super().__init__()
        # Reuse M4AClassifier structure but without pair_head
        base = M4AClassifier(
            num_classes=num_classes,
            embed_dim=embed_dim,
            num_st_layers=num_st_layers,
            num_queries=num_queries,
            num_perceiver_layers=num_perceiver_layers,
            num_cross_attn=num_cross_attn,
            head_dropout=head_dropout,
            head_drop_path_max=head_drop_path_max,
            backbone_drop_path_max=backbone_drop_path_max,
            pair_direction=False,
        )
        self.backbone = base.backbone
        self.head = base.head
        self.classifier = base.classifier
        self.pdh = PDH6PairHead(embed_dim=embed_dim, hidden_dim=pdh_hidden,
                                num_classes=num_classes)

    def forward(self, clips: torch.Tensor):
        """Returns (logits, per_frame_cls)."""
        tokens = self.backbone(clips)  # (B, T, N+1, D)
        per_frame_cls = tokens[:, :, 0, :]  # (B, T, D)
        feat = self.head(tokens)  # (B, D)
        logits = self.classifier(feat)  # (B, num_classes)
        return logits, per_frame_cls

    def load_mae_pretrain(self, ckpt_path: str) -> dict:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        return self.backbone.load_mae_weights(state)


# ----------------------------- MultiClip dataset -----------------------------

class MultiClipDataset(Dataset):
    """Returns 2 augmented views (clip_a, clip_b) of the same video plus label.

    Both views share the same temporal frame indices but get different
    spatial augmentations. HFlip applied independently with 18<->19 swap.
    """

    def __init__(self, zip_path: str, samples, image_size: int = 224,
                 num_frames: int = 4, aug_strength: str = "mild",
                 diff_tokens: bool = False):
        self.zip_path = zip_path
        self.samples = samples
        self.image_size = image_size
        self.num_frames = num_frames
        self.aug_strength = aug_strength
        self.diff_tokens = diff_tokens
        self._zf_ = None
        self.norm = T.Normalize(mean=list(MAE_MEAN), std=list(MAE_STD))
        # Aug params per strength
        if aug_strength == "mild":
            self._cj_strength = (0.15, 0.15, 0.15, 0.03)  # bright, contrast, sat, hue
            self._blur_prob = 0.3
            self._erase_prob = 0.0
        elif aug_strength == "strong":
            self._cj_strength = (0.30, 0.30, 0.30, 0.05)
            self._blur_prob = 0.4
            self._erase_prob = 0.25
        else:
            raise ValueError(f"Unknown aug_strength: {aug_strength}")

    def _zf(self):
        if self._zf_ is None:
            self._zf_ = zipfile.ZipFile(self.zip_path, "r")
        return self._zf_

    def _pick_indices(self, n_avail: int):
        if n_avail >= self.num_frames:
            bins = torch.linspace(0, n_avail, self.num_frames + 1).long().tolist()
            return [random.randint(bins[i], max(bins[i], bins[i + 1] - 1))
                    for i in range(self.num_frames)]
        return list(range(n_avail)) + [n_avail - 1] * (self.num_frames - n_avail)

    def _augment_view(self, pil_frames, label_in):
        """Apply one independent aug view. Returns (clip_tensor, label_view)."""
        label = label_in
        do_flip = random.random() < 0.5
        if do_flip:
            if label == 18:
                label = 19
            elif label == 19:
                label = 18
        do_blur = random.random() < self._blur_prob
        blur_sigma = random.uniform(0.1, 1.5) if do_blur else 0.0
        do_cj = random.random() < 0.5
        if do_cj:
            cj = T.ColorJitter(*self._cj_strength)
            fn_idx, b, c, s, hh = cj.get_params(cj.brightness, cj.contrast, cj.saturation, cj.hue)
        do_erase = random.random() < self._erase_prob
        erase_params = None
        if do_erase:
            # Erase params shared across the clip's frames (so it stays consistent)
            sz = self.image_size
            eh = random.randint(sz // 8, sz // 3)
            ew = random.randint(sz // 8, sz // 3)
            ei = random.randint(0, sz - eh)
            ej = random.randint(0, sz - ew)
            erase_params = (ei, ej, eh, ew)
        tensors = []
        for img in pil_frames:
            img = TF.resize(img, [self.image_size, self.image_size])
            if do_flip:
                img = TF.hflip(img)
            if do_blur:
                img = TF.gaussian_blur(img, kernel_size=5, sigma=blur_sigma)
            if do_cj:
                for op in fn_idx:
                    if op == 0: img = TF.adjust_brightness(img, b)
                    elif op == 1: img = TF.adjust_contrast(img, c)
                    elif op == 2: img = TF.adjust_saturation(img, s)
                    elif op == 3: img = TF.adjust_hue(img, hh)
            t = self.norm(TF.to_tensor(img))
            if erase_params is not None:
                ei, ej, eh, ew = erase_params
                t[:, ei:ei + eh, ej:ej + ew] = 0.0
            tensors.append(t)
        return torch.stack(tensors, dim=0), label

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name, label, frame_paths = self.samples[idx]
        zf = self._zf()
        indices = self._pick_indices(len(frame_paths))
        pil = []
        for i in indices:
            with zf.open(frame_paths[i], "r") as f:
                data = f.read()
            pil.append(Image.open(io.BytesIO(data)).convert("RGB"))
        clip_a, label_a = self._augment_view(pil, label)
        clip_b, label_b = self._augment_view(pil, label)
        if self.diff_tokens:
            clip_a = self._to_diff(clip_a)
            clip_b = self._to_diff(clip_b)
        return clip_a, label_a, clip_b, label_b, name

    @staticmethod
    def _to_diff(clip):
        # [f0, f1-f0, f2-f1, f3-f2]
        d = clip.clone()
        for t in range(1, clip.size(0)):
            d[t] = clip[t] - clip[t - 1]
        return d


# Eval dataset reuses M4AClipDataset (single view, no aug)


class DiffTokensWrapper(Dataset):
    """Wrap a Dataset that returns (clip, label, name) and apply DiffTokens to clip."""

    def __init__(self, base_ds):
        self.base = base_ds

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        out = self.base[idx]
        clip = out[0]
        d = clip.clone()
        for t in range(1, clip.size(0)):
            d[t] = clip[t] - clip[t - 1]
        return (d,) + tuple(out[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mae-ckpt", type=Path, required=True)
    ap.add_argument("--ckpt-out", type=Path, required=True)
    ap.add_argument("--ema-ckpt-out", type=Path, required=True)
    ap.add_argument("--swa-ckpt-out", type=Path, required=True)
    ap.add_argument("--zip-path", type=str, default="frames.zip")
    ap.add_argument("--train-csv", type=str, default="kaggle_data/train_video_labels.csv")
    ap.add_argument("--val-csv", type=str, default="kaggle_data/val_video_labels.csv")
    ap.add_argument("--metrics-out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--base-lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=1.5e-4)
    ap.add_argument("--llrd", type=float, default=0.65)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=int, default=8)
    ap.add_argument("--label-smoothing", type=float, default=0.15)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-classes", type=int, default=33)
    ap.add_argument("--head-dropout", type=float, default=0.30)
    ap.add_argument("--backbone-drop-path-max", type=float, default=0.30)
    ap.add_argument("--pdh-weight", type=float, default=0.3)
    ap.add_argument("--mc-weight", type=float, default=0.2)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--swa-start", type=int, default=40)
    ap.add_argument("--ema-snapshot-epochs", type=int, nargs="*", default=[20, 40])
    ap.add_argument("--val-probe-frac", type=float, default=0.2)
    ap.add_argument("--val-probe-seed", type=int, default=42)
    ap.add_argument("--diff-tokens", action="store_true",
                    help="apply [f0, f1-f0, f2-f1, f3-f2] transform on input")
    ap.add_argument("--aug-strength", choices=["mild", "strong"], default="mild")
    ap.add_argument("--resume-classifier", type=Path, default=None,
                    help="load full M4DClassifier state (model+ema) from a previous finetune ckpt for warm restart")
    args = ap.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"

    train_samples = collect_samples_from_csv(Path(args.zip_path), "train",
                                             Path(args.train_csv))
    val_samples = collect_samples_from_csv(Path(args.zip_path), "val",
                                           Path(args.val_csv))

    val_probe_samples = None
    if args.val_probe_frac > 0:
        rng = np.random.default_rng(args.val_probe_seed)
        perm = rng.permutation(len(val_samples))
        n_probe = int(args.val_probe_frac * len(val_samples))
        probe_set = set(perm[:n_probe].tolist())
        val_select_samples = [s for i, s in enumerate(val_samples) if i not in probe_set]
        val_probe_samples = [s for i, s in enumerate(val_samples) if i in probe_set]
        print(f"[ft] val split: select={len(val_select_samples)} probe={len(val_probe_samples)}", flush=True)
    else:
        val_select_samples = val_samples

    train_ds = MultiClipDataset(args.zip_path, train_samples,
                                aug_strength=args.aug_strength,
                                diff_tokens=args.diff_tokens)
    print(f"[ft] aug_strength={args.aug_strength}  diff_tokens={args.diff_tokens}", flush=True)
    val_ds = M4AClipDataset(args.zip_path, val_select_samples, is_training=False)
    if args.diff_tokens:
        val_ds = DiffTokensWrapper(val_ds)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              drop_last=True, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True,
                            persistent_workers=args.num_workers > 0)
    probe_loader = None
    if val_probe_samples is not None:
        probe_ds = M4AClipDataset(args.zip_path, val_probe_samples, is_training=False)
        if args.diff_tokens:
            probe_ds = DiffTokensWrapper(probe_ds)
        probe_loader = DataLoader(probe_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True,
                                  persistent_workers=args.num_workers > 0)
    print(f"[ft] train={len(train_ds)} val={len(val_ds)}", flush=True)

    model = M4DClassifier(num_classes=args.num_classes,
                          head_dropout=args.head_dropout,
                          backbone_drop_path_max=args.backbone_drop_path_max).to(device)
    report = model.load_mae_pretrain(str(args.mae_ckpt))
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[ft] loaded MAE: {report}  trainable {nparams:.1f}M params (m4d = m4a + PDH)", flush=True)

    # Simple param groups: backbone LLRD, head + classifier + PDH @ head_lr
    # We reuse the m4a LLRD logic from M4AClassifier; here build by hand for M4DClassifier.
    backbone_blocks_count = (len(model.backbone.spatial_blocks)
                             + len(model.backbone.st_blocks))
    n_layers = backbone_blocks_count + 2
    llrd = args.llrd
    lrs = [args.base_lr * (llrd ** (n_layers - 1 - i)) for i in range(n_layers)]

    groups: dict = {}

    def add(name, p, layer_idx, lr):
        decay = not (p.ndim == 1 or name.endswith(".bias")
                     or "pos_embed" in name or "cls_token" in name
                     or "temporal_scale" in name or "queries" in name)
        key = (layer_idx, decay, lr)
        groups.setdefault(key, []).append(p)

    for n, p in model.backbone.named_parameters(prefix="backbone"):
        if not p.requires_grad: continue
        if any(s in n for s in ("patch_embed", "cls_token", "pos_embed")) \
                and "spatial_blocks" not in n and "st_blocks" not in n:
            add(n, p, 0, lrs[0])
        elif n.startswith("backbone.spatial_blocks."):
            idx = int(n.split(".")[2])
            add(n, p, 1 + idx, lrs[1 + idx])
        elif n.startswith("backbone.st_blocks."):
            idx = int(n.split(".")[2])
            if ".vit_block." in n:
                add(n, p, 1 + len(model.backbone.spatial_blocks) + idx,
                    lrs[1 + len(model.backbone.spatial_blocks) + idx])
            else:
                add(n, p, n_layers - 1, args.head_lr)
        elif n == "backbone.encoder_norm.weight" or n == "backbone.encoder_norm.bias":
            add(n, p, n_layers - 1, lrs[-1])
        else:
            add(n, p, n_layers - 1, args.head_lr)

    for module_prefix, module in (("head", model.head), ("classifier", model.classifier),
                                  ("pdh", model.pdh)):
        for n, p in module.named_parameters(prefix=module_prefix):
            if not p.requires_grad: continue
            add(n, p, n_layers - 1, args.head_lr)

    pg = []
    for (layer_idx, decay, lr), params in groups.items():
        pg.append({"params": params, "lr": lr,
                   "weight_decay": args.weight_decay if decay else 0.0})
    optimizer = torch.optim.AdamW(pg, betas=(0.9, 0.999))

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs
    scheduler = make_lr(optimizer, total_steps, warmup_steps)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    decay = args.ema_decay
    def ema_avg(avg, mdl, num_avg):
        return decay * avg + (1.0 - decay) * mdl
    ema_model = AveragedModel(model, avg_fn=ema_avg).to(device)
    swa_model: AveragedModel | None = None

    # Warm restart from a previous finetune ckpt: load full classifier state
    # into both the live model and the EMA snapshot.
    if args.resume_classifier is not None:
        ck = torch.load(args.resume_classifier, map_location="cpu", weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        state = {k: v for k, v in state.items() if k != "n_averaged"}
        miss, unex = model.load_state_dict(state, strict=False)
        ema_model.module.load_state_dict(state, strict=False)
        print(f"[resume-classifier] loaded {args.resume_classifier.name}  "
              f"miss={len(miss)} unex={len(unex)}", flush=True)

    args.ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    args.ema_ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    args.swa_ckpt_out.parent.mkdir(parents=True, exist_ok=True)

    best_val = 0.0
    best_ema_val = 0.0
    metrics: list[dict] = []
    step = 0
    print(f"[ft] steps/epoch={steps_per_epoch} total_steps={total_steps}", flush=True)

    def evaluate_m4d(m, loader, dev):
        m.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for clip, y, _ in loader:
                clip = clip.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = m(clip)
                    if isinstance(out, tuple):
                        logits = out[0]
                    else:
                        logits = out
                pred = logits.argmax(1)
                correct += int((pred == y).sum())
                total += y.size(0)
        return correct / max(1, total)

    for epoch in range(args.epochs):
        model.train(); ema_model.train()
        running_ce, running_pdh, running_mc, n_train = 0.0, 0.0, 0.0, 0
        t0 = time.monotonic()
        for clip_a, y_a, clip_b, y_b, _ in train_loader:
            clip_a = clip_a.to(device, non_blocking=True)
            clip_b = clip_b.to(device, non_blocking=True)
            y_a = y_a.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True)
            B = clip_a.size(0)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits_a, cls_a = model(clip_a)
                    logits_b, cls_b = model(clip_b)
                    ce_a = F.cross_entropy(logits_a, y_a, label_smoothing=args.label_smoothing)
                    ce_b = F.cross_entropy(logits_b, y_b, label_smoothing=args.label_smoothing)
                    ce = 0.5 * (ce_a + ce_b)

                    pdh_a = model.pdh(cls_a)
                    pdh_b = model.pdh(cls_b)
                    pdh_ce_a = F.cross_entropy(pdh_a, y_a, label_smoothing=args.label_smoothing)
                    pdh_ce_b = F.cross_entropy(pdh_b, y_b, label_smoothing=args.label_smoothing)
                    pdh_loss = 0.5 * (pdh_ce_a + pdh_ce_b)

                    # Symmetric KL between view-a and view-b
                    p_a = F.softmax(logits_a, dim=-1).clamp_min(1e-8)
                    p_b = F.softmax(logits_b, dim=-1).clamp_min(1e-8)
                    kl_ab = (p_a * (p_a.log() - p_b.log())).sum(-1).mean()
                    kl_ba = (p_b * (p_b.log() - p_a.log())).sum(-1).mean()
                    mc_loss = 0.5 * (kl_ab + kl_ba)

                    loss = ce + args.pdh_weight * pdh_loss + args.mc_weight * mc_loss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer); scaler.update()
            else:
                logits_a, cls_a = model(clip_a)
                logits_b, cls_b = model(clip_b)
                ce_a = F.cross_entropy(logits_a, y_a, label_smoothing=args.label_smoothing)
                ce_b = F.cross_entropy(logits_b, y_b, label_smoothing=args.label_smoothing)
                ce = 0.5 * (ce_a + ce_b)
                pdh_a = model.pdh(cls_a)
                pdh_b = model.pdh(cls_b)
                pdh_loss = 0.5 * (F.cross_entropy(pdh_a, y_a, label_smoothing=args.label_smoothing)
                                  + F.cross_entropy(pdh_b, y_b, label_smoothing=args.label_smoothing))
                p_a = F.softmax(logits_a, dim=-1).clamp_min(1e-8)
                p_b = F.softmax(logits_b, dim=-1).clamp_min(1e-8)
                kl_ab = (p_a * (p_a.log() - p_b.log())).sum(-1).mean()
                kl_ba = (p_b * (p_b.log() - p_a.log())).sum(-1).mean()
                mc_loss = 0.5 * (kl_ab + kl_ba)
                loss = ce + args.pdh_weight * pdh_loss + args.mc_weight * mc_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            scheduler.step()
            with torch.no_grad():
                ema_model.update_parameters(model)
            step += 1
            running_ce += float(ce) * B
            running_pdh += float(pdh_loss) * B
            running_mc += float(mc_loss) * B
            n_train += B

        avg_ce = running_ce / max(1, n_train)
        avg_pdh = running_pdh / max(1, n_train)
        avg_mc = running_mc / max(1, n_train)
        elapsed_train = time.monotonic() - t0

        live_val = evaluate_m4d(model, val_loader, device)
        ema_val = evaluate_m4d(ema_model, val_loader, device)
        probe_live = probe_ema = None
        probe_str = ""
        if probe_loader is not None:
            probe_live = evaluate_m4d(model, probe_loader, device)
            probe_ema = evaluate_m4d(ema_model, probe_loader, device)
            probe_str = f"  probe_ema={probe_ema:.4f} (Δ{ema_val - probe_ema:+.4f})"

        swa_val_str = ""
        swa_val = None
        if epoch + 1 >= args.swa_start:
            if swa_model is None:
                swa_model = AveragedModel(model).to(device)
            swa_model.update_parameters(ema_model.module)
            swa_val = evaluate_m4d(swa_model, val_loader, device)
            swa_val_str = f"  swa={swa_val:.4f}"

        elapsed = time.monotonic() - t0
        lr0 = scheduler.get_last_lr()[0]
        print(f"== ep {epoch+1}/{args.epochs}  ce={avg_ce:.4f}  pdh={avg_pdh:.4f}  mc={avg_mc:.4f}  "
              f"live={live_val:.4f}  ema={ema_val:.4f}{swa_val_str}  "
              f"best_ema={best_ema_val:.4f}{probe_str}  lr={lr0:.2e}  "
              f"({elapsed_train:.0f}s train, {elapsed:.0f}s total)", flush=True)

        metrics.append({"epoch": epoch + 1, "ce": avg_ce, "pdh": avg_pdh, "mc": avg_mc,
                        "live_val": live_val, "ema_val": ema_val, "swa_val": swa_val,
                        "probe_ema": probe_ema, "lr": lr0})
        if args.metrics_out:
            with open(args.metrics_out, "w") as f:
                json.dump(metrics, f, indent=2)

        if live_val > best_val:
            best_val = live_val
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "epoch": epoch + 1, "val": live_val}, args.ckpt_out)
        if ema_val > best_ema_val:
            best_ema_val = ema_val
            torch.save({"model": ema_model.module.state_dict(), "args": vars(args),
                        "epoch": epoch + 1, "val": ema_val}, args.ema_ckpt_out)
        if swa_model is not None:
            torch.save({"model": swa_model.module.state_dict(), "args": vars(args),
                        "epoch": epoch + 1, "val": swa_val}, args.swa_ckpt_out)
        if (epoch + 1) in args.ema_snapshot_epochs:
            snap = args.ema_ckpt_out.with_name(
                args.ema_ckpt_out.stem + f"_ep{epoch+1}" + args.ema_ckpt_out.suffix
            )
            torch.save({"model": ema_model.module.state_dict(), "args": vars(args),
                        "epoch": epoch + 1, "val": ema_val, "time_driven": True}, snap)
            print(f"  [snap] EMA ep{epoch+1} -> {snap.name}", flush=True)

    print(f"[ft] DONE. best_live={best_val:.4f}  best_ema={best_ema_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
