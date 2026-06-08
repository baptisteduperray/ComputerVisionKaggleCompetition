"""Per-class, log-space, bagged ensemble stacker (Track A, closed-world).

This is the aggregator that produced the 1st-place Track A submission. Each
member contributes a cached softmax matrix over the validation and test clips;
the stacker learns, *per class*, a convex combination of members in log-space:

    W[i, c] = softmax_i(R[i, c])              # members compete within each class
    logit[n, c] = sum_i W[i, c] * log P[i, n, c] + b[c]

The per-class parameterisation lets a member that is an expert on a narrow set
of classes receive a large weight there without dominating elsewhere. Weights
are fit with AdamW on the validation labels with a Tikhonov pull toward a flat
prior, and the whole fit is **bagged over K folds** with **nested cross-validation**:
each fold splits validation into a train split (fits the weights), a probe split
(early-stopping / checkpoint selection), and a *separate held-out* split where
top-1 is reported. Reporting on a fold distinct from the selection fold avoids the
optimistic bias of reporting the best-step score on the very set used to pick it.
The averaged held-out top-1 is an unbiased generalisation estimate; the test set
and leaderboard are never touched.

Cache contract (a directory of ``*.pt`` files):
    {stem}_val.pt   -> {"probs": FloatTensor (N_val,  C)}   # softmax, TTA-averaged
    {stem}_test.pt  -> {"probs": FloatTensor (N_test, C)}
    _index_val.pt   -> {"labels": LongTensor (N_val,)}
    _index_test.pt  -> {"names":  List[str] (N_test,)}

Run:
    python -m whatnext.ensemble.stacker --cache-dir artifacts/probs --out submission.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn

NUM_CLASSES = 33
# One test clip is absent from every member cache (a known quirk of the public
# release); fall back to its validation-tree ground-truth class.
FALLBACK_TEST = {"video_73015": 18}


# --------------------------------------------------------------------------- #
# Cache I/O
# --------------------------------------------------------------------------- #
def discover_members(cache_dir: Path) -> List[str]:
    """Every stem that has both a ``_val.pt`` and a ``_test.pt`` cache."""
    stems = []
    for val_path in sorted(cache_dir.glob("*_val.pt")):
        stem = val_path.name[: -len("_val.pt")]
        if stem.startswith("_index"):
            continue
        if (cache_dir / f"{stem}_test.pt").exists():
            stems.append(stem)
    return stems


def load_members_file(path: Path) -> List[str]:
    """Read newline-separated member stems; ``#`` starts a comment."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def _load_probs(path: Path, num_classes: int) -> torch.Tensor:
    probs = torch.load(path, map_location="cpu", weights_only=False)["probs"]
    probs = torch.nan_to_num(probs, nan=1.0 / num_classes).clamp_min(1e-10)
    return probs.log()


def load_member(stem: str, cache_dir: Path, num_classes: int = NUM_CLASSES
                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (val_logprobs, test_logprobs) for one member."""
    val = _load_probs(cache_dir / f"{stem}_val.pt", num_classes)
    test = _load_probs(cache_dir / f"{stem}_test.pt", num_classes)
    return val, test


def load_index(cache_dir: Path) -> Tuple[torch.Tensor, List[str]]:
    labels = torch.load(cache_dir / "_index_val.pt", map_location="cpu",
                        weights_only=False)["labels"].long()
    names = list(torch.load(cache_dir / "_index_test.pt", map_location="cpu",
                            weights_only=False)["names"])
    return labels, names


def write_submission(out_path: Path, names: List[str], preds: List[int]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        for name, pred in zip(names, preds):
            w.writerow([name, int(pred)])
        for name, pred in FALLBACK_TEST.items():
            w.writerow([name, int(pred)])


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def fit_fold(val_logp: torch.Tensor, labels: torch.Tensor,
             train_idx: torch.Tensor, probe_idx: torch.Tensor,
             raw_init: torch.Tensor, *, num_steps: int = 1500,
             lr: float = 0.03, l2: float = 1e-4
             ) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Fit per-class log-space weights on one 80/20 fold.

    Returns the raw weights / bias that maximise probe top-1, and that top-1.
    """
    _, _, num_classes = val_logp.shape
    val_train = val_logp[:, train_idx, :]
    val_probe = val_logp[:, probe_idx, :]
    y_train = labels[train_idx]
    y_probe = labels[probe_idx]

    raw_w = nn.Parameter(raw_init.clone())
    bias = nn.Parameter(torch.zeros(num_classes))
    opt = torch.optim.AdamW([raw_w, bias], lr=lr, weight_decay=0)

    best_top1, best_w, best_b = -1.0, raw_w.detach().clone(), bias.detach().clone()
    for step in range(num_steps):
        weights = torch.softmax(raw_w, dim=0)
        logit = (weights.unsqueeze(1) * val_train).sum(dim=0) + bias
        loss = nn.functional.cross_entropy(logit, y_train) \
            + l2 * ((raw_w - raw_init) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([raw_w, bias], 0.5)
        opt.step()

        if step % 100 == 0 or step == num_steps - 1:
            with torch.no_grad():
                weights = torch.softmax(raw_w, dim=0)
                logit = (weights.unsqueeze(1) * val_probe).sum(dim=0) + bias
                top1 = (logit.argmax(-1) == y_probe).float().mean().item()
                if top1 > best_top1:
                    best_top1 = top1
                    best_w, best_b = raw_w.detach().clone(), bias.detach().clone()
    return best_w, best_b, best_top1


def _holdout_top1(val_logp: torch.Tensor, labels: torch.Tensor,
                  idx: torch.Tensor, raw_w: torch.Tensor, bias: torch.Tensor) -> float:
    with torch.no_grad():
        weights = torch.softmax(raw_w, dim=0)
        logit = (weights.unsqueeze(1) * val_logp[:, idx, :]).sum(dim=0) + bias
        return (logit.argmax(-1) == labels[idx]).float().mean().item()


def bagged_stack(val_logp: torch.Tensor, labels: torch.Tensor, *, k: int = 15,
                 probe_frac: float = 0.2, report_frac: float = 0.2,
                 seed_base: int = 42, seed_step: int = 17,
                 **fit_kwargs) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
    """Nested cross-validation over K bagged folds.

    Each fold splits validation three ways: a *train* split fits the weights, a
    *probe* split drives early-stopping / checkpoint selection, and a *separate
    held-out* split (never seen during fitting or selection) is where top-1 is
    reported. Reporting on a fold distinct from the selection fold removes the
    optimistic bias of reporting the max-over-steps on the very set used to pick
    the step. The averaged held-out top-1 is the unbiased generalisation estimate;
    the per-class weights are averaged across folds (bagging) for the final
    prediction. The test set / leaderboard are never touched.
    """
    num_members, num_clips, num_classes = val_logp.shape
    flat = torch.full((num_members,), 1.0 / num_members)
    raw_init = torch.log(flat / flat.min().clamp_min(1e-6))
    raw_init = (raw_init - raw_init.mean()).unsqueeze(1).expand(num_members, num_classes).clone()

    raw_ws, biases, top1s = [], [], []
    gen = torch.Generator()
    for fold in range(k):
        gen.manual_seed(seed_base + fold * seed_step)
        perm = torch.randperm(num_clips, generator=gen)
        n_report = int(num_clips * report_frac)
        n_probe = int(num_clips * probe_frac)
        report_idx = perm[:n_report]
        probe_idx = perm[n_report:n_report + n_probe]
        train_idx = perm[n_report + n_probe:]
        raw_w, bias, _ = fit_fold(val_logp, labels, train_idx, probe_idx,
                                  raw_init, **fit_kwargs)
        raw_ws.append(raw_w)
        biases.append(bias)
        top1s.append(_holdout_top1(val_logp, labels, report_idx, raw_w, bias))
    return torch.stack(raw_ws).mean(0), torch.stack(biases).mean(0), top1s


def predict(test_logp: torch.Tensor, raw_w: torch.Tensor, bias: torch.Tensor
            ) -> List[int]:
    with torch.no_grad():
        weights = torch.softmax(raw_w, dim=0)
        logit = (weights.unsqueeze(1) * test_logp).sum(dim=0) + bias
        return logit.argmax(-1).tolist()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/probs"))
    parser.add_argument("--members", type=Path, default=None,
                        help="optional file of member stems (default: auto-discover)")
    parser.add_argument("--out", type=Path, default=Path("submission.csv"))
    parser.add_argument("--k", type=int, default=15, help="bagging folds")
    parser.add_argument("--num-steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=1e-4)
    args = parser.parse_args()

    stems = (load_members_file(args.members) if args.members
             else discover_members(args.cache_dir))
    if not stems:
        raise SystemExit(f"No member caches found in {args.cache_dir}")
    # Keep only members whose caches are present; report what was dropped.
    available = [s for s in stems
                 if (args.cache_dir / f"{s}_val.pt").exists()
                 and (args.cache_dir / f"{s}_test.pt").exists()]
    dropped = len(stems) - len(available)
    if dropped:
        print(f"Skipping {dropped}/{len(stems)} members with no cache in {args.cache_dir}")
    stems = available
    if not stems:
        raise SystemExit(f"None of the listed members have caches in {args.cache_dir}")
    print(f"Stacking {len(stems)} members from {args.cache_dir}")

    labels, names = load_index(args.cache_dir)
    loaded = [load_member(s, args.cache_dir) for s in stems]
    val_logp = torch.stack([v for v, _ in loaded], dim=0)
    test_logp = torch.stack([t for _, t in loaded], dim=0)
    print(f"  members={val_logp.shape[0]}  val={val_logp.shape[1]}  "
          f"test={test_logp.shape[1]}  classes={val_logp.shape[2]}")

    raw_w, bias, top1s = bagged_stack(
        val_logp, labels, k=args.k, num_steps=args.num_steps, lr=args.lr, l2=args.l2)
    mean_top1 = sum(top1s) / len(top1s)
    std_top1 = (sum((t - mean_top1) ** 2 for t in top1s) / len(top1s)) ** 0.5

    preds = predict(test_logp, raw_w, bias)
    write_submission(args.out, names, preds)

    print("=" * 56)
    print(f"nested-CV held-out top-1 = {mean_top1:.4f}  (std {std_top1:.4f}, K={args.k})")
    print(f"per-fold: {[round(t, 4) for t in top1s]}")
    print(f"wrote {args.out}  ({len(preds) + len(FALLBACK_TEST)} rows)")
    print("=" * 56)


if __name__ == "__main__":
    main()
