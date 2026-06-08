"""Track A VideoMAE-S finetune with selectable head.

CLI:
    python -m whatnext.finetune.track_a_videomae \
        --head-type {attentive,perceiver,lstm} \
        --mae-ckpt <m5_pretrain_best.pt> \
        --ckpt-out <out.pt> --ema-ckpt-out <ema.pt> --swa-ckpt-out <swa.pt>

Reuses the shared training loop (dataset, schedule, EMA/SWA, val probe, pair_dir).
Loads MAE weights from the pretrain checkpoint (TubeBackbone).

Supports the pseudo-label UNION path: pass --pseudo-test-csv to concatenate
pseudo-labeled test samples to the training set.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.swa_utils import AveragedModel

from whatnext.models.videomae_vits import M5Classifier
from whatnext.data.clip_transforms import M4AClipDataset
from whatnext.finetune._loops import make_lr, evaluate
from whatnext.data.zip_dataset import collect_samples_from_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-type", choices=["attentive", "perceiver", "lstm", "hybrid"],
                    default="attentive")
    ap.add_argument("--mae-ckpt", type=Path, required=True)
    ap.add_argument("--ckpt-out", type=Path, required=True)
    ap.add_argument("--ema-ckpt-out", type=Path, required=True)
    ap.add_argument("--swa-ckpt-out", type=Path, required=True)
    ap.add_argument("--zip-path", type=str, default="frames.zip")
    ap.add_argument("--train-csv", type=str,
                    default="kaggle_data/train_video_labels.csv")
    ap.add_argument("--val-csv", type=str,
                    default="kaggle_data/val_video_labels.csv")
    ap.add_argument("--metrics-out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16,
                    help="m5 backbone is smaller (ViT-S), can use bigger batch")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--base-lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=1.5e-4)
    ap.add_argument("--llrd", type=float, default=0.70,
                    help="ViT-S can use 0.70 (vs 0.65 for ViT-B)")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=int, default=8)
    ap.add_argument("--label-smoothing", type=float, default=0.15)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-classes", type=int, default=33)
    ap.add_argument("--embed-dim", type=int, default=384, help="ViT-S=384, ViT-B=768")
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=6, help="ViT-S=6, ViT-B=12")
    ap.add_argument("--tubelet-size", type=int, default=2, help="our VideoMAE-B (m5b) uses 1")
    ap.add_argument("--num-queries", type=int, default=16)
    ap.add_argument("--num-perceiver-layers", type=int, default=4)
    ap.add_argument("--lstm-hidden", type=int, default=192)
    ap.add_argument("--head-dropout", type=float, default=0.30)
    ap.add_argument("--backbone-drop-path-max", type=float, default=0.20)
    ap.add_argument("--pair-direction", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--pair-dir-weight", type=float, default=0.3)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--swa-start", type=int, default=40)
    ap.add_argument("--ema-snapshot-epochs", type=int, nargs="*",
                    default=[20, 40])
    ap.add_argument("--val-probe-frac", type=float, default=0.2)
    ap.add_argument("--val-probe-seed", type=int, default=42)
    ap.add_argument("--resume-classifier", type=Path, default=None,
                    help="load full M5Classifier state (model+ema) from a previous finetune ckpt for warm restart")
    ap.add_argument("--pseudo-test-csv", type=Path, default=None,
                    help="CSV with pseudo-labels for test split; concatenated to train_samples")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"

    train_samples = collect_samples_from_csv(Path(args.zip_path), "train",
                                             Path(args.train_csv))
    if args.pseudo_test_csv and args.pseudo_test_csv.is_file():
        pseudo_samples = collect_samples_from_csv(
            Path(args.zip_path), "test", args.pseudo_test_csv)
        print(f"[ft] +{len(pseudo_samples)} pseudo-labeled test samples added", flush=True)
        train_samples = train_samples + pseudo_samples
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

    train_ds = M4AClipDataset(args.zip_path, train_samples, is_training=True)
    val_ds = M4AClipDataset(args.zip_path, val_select_samples, is_training=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              drop_last=True, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True,
                            persistent_workers=args.num_workers > 0)
    probe_loader = None
    if val_probe_samples is not None:
        probe_ds = M4AClipDataset(args.zip_path, val_probe_samples, is_training=False)
        probe_loader = DataLoader(probe_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=True,
                                  persistent_workers=args.num_workers > 0)
    print(f"[ft] train={len(train_ds)} val={len(val_ds)}"
          + (f" probe={len(probe_ds)}" if probe_loader else ""), flush=True)

    model = M5Classifier(
        num_classes=args.num_classes,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        tubelet_size=args.tubelet_size,
        head_type=args.head_type,
        num_queries=args.num_queries,
        num_perceiver_layers=args.num_perceiver_layers,
        lstm_hidden=args.lstm_hidden,
        head_dropout=args.head_dropout,
        backbone_drop_path_max=args.backbone_drop_path_max,
        pair_direction=args.pair_direction,
    ).to(device)
    print(f"[ft] embed_dim={args.embed_dim} depth={args.depth} heads={args.num_heads} tubelet={args.tubelet_size}", flush=True)

    report = model.load_mae_pretrain(str(args.mae_ckpt))
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[ft head={args.head_type}] loaded MAE: {report}  trainable {nparams:.1f}M", flush=True)

    # Simple LLRD: backbone blocks get decayed LR, head/classifier get head_lr.
    backbone_blocks = list(model.backbone.blocks)
    depth = len(backbone_blocks)
    decay_factor = args.llrd
    block_lrs = [args.base_lr * (decay_factor ** (depth - i)) for i in range(depth + 1)]
    # block_lrs[0] = patch_embed/cls/pos, block_lrs[i+1] = block i, block_lrs[-1] = top

    groups = []
    # Embed group
    embed_params = []
    for n, p in model.backbone.named_parameters():
        if n.startswith("patch_embed") or n == "cls_token" or n == "pos_embed":
            embed_params.append(p)
    if embed_params:
        groups.append({"params": embed_params, "lr": block_lrs[0],
                       "weight_decay": args.weight_decay})
    # Block groups
    for i, blk in enumerate(backbone_blocks):
        groups.append({"params": list(blk.parameters()), "lr": block_lrs[i + 1],
                       "weight_decay": args.weight_decay})
    # backbone.norm
    groups.append({"params": list(model.backbone.norm.parameters()),
                   "lr": block_lrs[-1], "weight_decay": 0.0})
    # Head + classifier + pair_head
    head_params = list(model.probe.parameters()) + list(model.classifier.parameters())
    if model.pair_head is not None:
        head_params += list(model.pair_head.parameters())
    groups.append({"params": head_params, "lr": args.head_lr,
                   "weight_decay": args.weight_decay})

    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs
    scheduler = make_lr(optimizer, total_steps, warmup_steps)

    decay = args.ema_decay

    def ema_avg(avg, mdl, num_avg):
        return decay * avg + (1.0 - decay) * mdl

    ema_model = AveragedModel(model, avg_fn=ema_avg).to(device)
    swa_model: AveragedModel | None = None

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

    for epoch in range(args.epochs):
        model.train()
        ema_model.train()
        running_ce, running_dir, n_train = 0.0, 0.0, 0
        t0 = time.monotonic()
        for clip, y, _ in train_loader:
            clip = clip.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            B = clip.size(0)
            optimizer.zero_grad(set_to_none=True)
            if args.pair_direction and model.pair_head is not None:
                clip_rev = torch.flip(clip, dims=[1])
                clip_all = torch.cat([clip, clip_rev], dim=0)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits_all, feat_all = model(clip_all, return_feat=True)
                        ce = F.cross_entropy(logits_all[:B], y,
                                             label_smoothing=args.label_smoothing)
                        dir_logits = model.pair_head(feat_all)
                        dir_target = torch.cat([torch.ones(B, device=device),
                                                torch.zeros(B, device=device)])
                        dir_loss = F.binary_cross_entropy_with_logits(
                            dir_logits, dir_target)
                        loss = ce + args.pair_dir_weight * dir_loss
                else:
                    logits_all, feat_all = model(clip_all, return_feat=True)
                    ce = F.cross_entropy(logits_all[:B], y,
                                         label_smoothing=args.label_smoothing)
                    dir_logits = model.pair_head(feat_all)
                    dir_target = torch.cat([torch.ones(B, device=device),
                                            torch.zeros(B, device=device)])
                    dir_loss = F.binary_cross_entropy_with_logits(
                        dir_logits, dir_target)
                    loss = ce + args.pair_dir_weight * dir_loss
            else:
                dir_loss = torch.tensor(0.0, device=device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(clip)
                        ce = F.cross_entropy(logits, y,
                                             label_smoothing=args.label_smoothing)
                        loss = ce
                else:
                    logits = model(clip)
                    ce = F.cross_entropy(logits, y,
                                         label_smoothing=args.label_smoothing)
                    loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                ema_model.update_parameters(model)
            step += 1
            running_ce += float(ce) * B
            running_dir += float(dir_loss) * B
            n_train += B

        avg_ce = running_ce / max(1, n_train)
        avg_dir = running_dir / max(1, n_train)
        elapsed_train = time.monotonic() - t0

        live_val = evaluate(model, val_loader, device)
        ema_val = evaluate(ema_model, val_loader, device)
        probe_live = probe_ema = None
        probe_str = ""
        if probe_loader is not None:
            probe_live = evaluate(model, probe_loader, device)
            probe_ema = evaluate(ema_model, probe_loader, device)
            gap_live = live_val - probe_live
            gap_ema = ema_val - probe_ema
            probe_str = (f"  probe_live={probe_live:.4f} (Δ{gap_live:+.4f})"
                         f"  probe_ema={probe_ema:.4f} (Δ{gap_ema:+.4f})")

        swa_val_str = ""
        swa_val = None
        if epoch + 1 >= args.swa_start:
            if swa_model is None:
                swa_model = AveragedModel(model).to(device)
            swa_model.update_parameters(ema_model.module)
            swa_val = evaluate(swa_model, val_loader, device)
            swa_val_str = f"  swa={swa_val:.4f}"

        elapsed = time.monotonic() - t0
        lr0 = scheduler.get_last_lr()[0]
        print(f"== ep {epoch+1}/{args.epochs}  "
              f"ce={avg_ce:.4f}  dir={avg_dir:.4f}  "
              f"live={live_val:.4f}  ema={ema_val:.4f}{swa_val_str}  "
              f"best_ema={best_ema_val:.4f}{probe_str}  lr={lr0:.2e}  "
              f"({elapsed_train:.0f}s train, {elapsed:.0f}s total)", flush=True)

        metrics.append({
            "epoch": epoch + 1, "ce": avg_ce, "dir": avg_dir,
            "live_val": live_val, "ema_val": ema_val,
            "swa_val": swa_val, "lr": lr0,
            "probe_live": probe_live, "probe_ema": probe_ema,
        })
        if args.metrics_out:
            with open(args.metrics_out, "w") as f:
                json.dump(metrics, f, indent=2)

        if live_val > best_val:
            best_val = live_val
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "epoch": epoch + 1, "val": live_val},
                       args.ckpt_out)
        if ema_val > best_ema_val:
            best_ema_val = ema_val
            torch.save({"model": ema_model.module.state_dict(),
                        "args": vars(args), "epoch": epoch + 1, "val": ema_val},
                       args.ema_ckpt_out)
        if swa_model is not None:
            torch.save({"model": swa_model.module.state_dict(),
                        "args": vars(args), "epoch": epoch + 1, "val": swa_val},
                       args.swa_ckpt_out)
        if (epoch + 1) in args.ema_snapshot_epochs:
            snap_path = args.ema_ckpt_out.with_name(
                args.ema_ckpt_out.stem + f"_ep{epoch + 1}"
                + args.ema_ckpt_out.suffix
            )
            torch.save({"model": ema_model.module.state_dict(),
                        "args": vars(args), "epoch": epoch + 1, "val": ema_val,
                        "time_driven": True}, snap_path)
            print(f"  [snap] EMA ep{epoch+1} -> {snap_path.name}", flush=True)

    print(f"[ft] DONE. best_live={best_val:.4f}  best_ema={best_ema_val:.4f}",
          flush=True)


if __name__ == "__main__":
    main()
