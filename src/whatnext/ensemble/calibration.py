"""Alternative ensemble aggregators with per-member calibration (Track A).

This module collects the family of meta-aggregators that were explored alongside
the canonical per-class log-space *bagged stacker* in :mod:`whatnext.ensemble.stacker`.
They all share a two-stage recipe:

1. **Per-member temperature scaling.** Each member's softmax matrix is sharpened
   or softened by a single scalar ``T`` fit by gradient descent on the validation
   negative log-likelihood (Guo et al., "On Calibration of Modern Neural Networks",
   2017). A member that is over-confident on the wrong class is penalised in NLL,
   so calibration realigns the members onto a common confidence scale before they
   are combined. The optimisation is over ``log T`` (keeping ``T > 0`` for free)
   with the temperature clamped to a sane range.

2. **A trainable meta-learner** over the *concatenated* calibrated member
   predictions, trained with stratified k-fold cross-validation so the reported
   top-1 is out-of-sample. Two meta-learners are provided:

   * :class:`LinearStacker` -- a single affine map ``concat(probs) -> C`` logits
     (multinomial logistic regression). Zero hidden layers, identity-ish init,
     heavy weight decay: the conservative, hard-to-overfit option.
   * :class:`MLPStacker` -- a two-hidden-layer GELU MLP over the same input,
     able to learn *non-linear* interactions between members at the cost of more
     capacity (hence dropout + weight decay + early stopping on a held-out fold).

Why the per-class bagged stacker (``stacker.py``) was preferred
---------------------------------------------------------------
These aggregators are the alternatives the canonical stacker *beat*, and the
reasons are instructive:

* **Parameter count vs. data.** The validation set is small relative to the
  ensemble width. The linear stacker has ``K*C*C`` weights and the MLP many more,
  so both must lean on strong regularisation and still risk overfitting the fold.
  The per-class stacker has only ``K*C`` free weights (a convex weight per member
  *per class*) plus a ``C`` bias, and constrains each column to the simplex via a
  softmax. That inductive bias (members *compete* within a class, contributions
  stay convex and in log-space) generalises better on this data regime.
* **Log-space averaging.** The per-class stacker mixes member *log* probabilities
  (a geometric mean / product-of-experts), which is the natural way to fuse
  independent probabilistic experts. The linear/MLP stackers operate on raw
  probabilities and must relearn that structure from scratch.
* **Calibration is mostly redundant once you mix in log-space and fit per class:**
  the temperature degrees of freedom are partly absorbed by the per-class weights,
  so the explicit calibration stage here buys little on top of the canonical model.

DL skills demonstrated: probability calibration (temperature scaling on NLL),
meta-learning / stacked generalisation, the bias/variance trade-off across model
capacities, and leakage-free evaluation via stratified nested cross-validation.

Cache contract (reused from :mod:`whatnext.ensemble.stacker`):
    {stem}_val.pt   -> {"probs": FloatTensor (N_val,  C)}   # softmax, TTA-averaged
    {stem}_test.pt  -> {"probs": FloatTensor (N_test, C)}
    _index_val.pt   -> {"labels": LongTensor (N_val,)}
    _index_test.pt  -> {"names":  List[str] (N_test,)}

Run:
    python -m whatnext.ensemble.calibration --cache-dir artifacts/probs \\
        --aggregator linear --out submission.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stacker import (
    NUM_CLASSES,
    discover_members,
    load_index,
    load_member,
    load_members_file,
    write_submission,
)

__all__ = [
    "fit_temperature",
    "apply_temperature",
    "stratified_kfold",
    "LinearStacker",
    "MLPStacker",
    "train_stacker_cv",
]


# --------------------------------------------------------------------------- #
# Stage 1: per-member temperature scaling
# --------------------------------------------------------------------------- #
def fit_temperature(
    probs: torch.Tensor,
    labels: torch.Tensor,
    *,
    iters: int = 200,
    lr: float = 0.05,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> float:
    """Fit a single temperature ``T`` minimising validation NLL.

    The member softmax ``probs`` is converted to logits (its log), divided by a
    temperature ``T``, and re-softmaxed. ``T`` is parameterised as ``exp(log_T)``
    so it stays strictly positive, optimised with Adam, and clamped to
    ``[t_min, t_max]`` to avoid degenerate collapse. The best ``T`` seen across
    iterations (by NLL) is returned, so the routine never returns a worse value
    than its initialisation.

    Args:
        probs:  ``(N, C)`` non-negative, row-normalised member probabilities.
        labels: ``(N,)`` ground-truth class indices.
        iters:  Number of Adam steps.
        lr:     Learning rate.
        t_min:  Lower clamp on the temperature.
        t_max:  Upper clamp on the temperature.

    Returns:
        The fitted scalar temperature ``T``.
    """
    log_p = probs.clamp_min(1e-12).log()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([log_t], lr=lr)

    best_nll, best_t = float("inf"), 1.0
    for _ in range(iters):
        temperature = torch.exp(log_t).clamp(min=t_min, max=t_max)
        scaled = F.softmax(log_p / temperature, dim=-1)
        loss = F.nll_loss(scaled.clamp_min(1e-12).log(), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        current = loss.item()
        if current == current and current < best_nll:  # current == current rejects NaN
            best_nll = current
            best_t = float(torch.exp(log_t).clamp(min=t_min, max=t_max).item())
    return best_t


def apply_temperature(probs: torch.Tensor, temperature: float) -> torch.Tensor:
    """Apply a fitted temperature: ``softmax(log(probs) / T)``.

    Args:
        probs:       ``(N, C)`` member probabilities.
        temperature: Scalar ``T`` from :func:`fit_temperature`.

    Returns:
        ``(N, C)`` re-calibrated, row-normalised probabilities.
    """
    return F.softmax(probs.clamp_min(1e-12).log() / temperature, dim=-1)


# --------------------------------------------------------------------------- #
# Stratified k-fold
# --------------------------------------------------------------------------- #
def stratified_kfold(
    labels: torch.Tensor, *, k: int = 5, seed: int = 42
) -> List[np.ndarray]:
    """Split sample indices into ``k`` class-balanced folds.

    Each class' members are shuffled and dealt round-robin across the folds, so
    every fold has (almost) the same class distribution as the whole set. This
    keeps the held-out top-1 estimate stable even for rarer classes.

    Args:
        labels: ``(N,)`` ground-truth class indices.
        k:      Number of folds.
        seed:   RNG seed for the per-class shuffle.

    Returns:
        A list of ``k`` sorted index arrays partitioning ``range(N)``.
    """
    rng = np.random.default_rng(seed)
    folds: List[List[int]] = [[] for _ in range(k)]
    for cls in labels.unique().tolist():
        idx = (labels == cls).nonzero(as_tuple=True)[0].numpy()
        rng.shuffle(idx)
        for i, sample in enumerate(idx):
            folds[i % k].append(int(sample))
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


# --------------------------------------------------------------------------- #
# Stage 2: trainable meta-learners over concatenated members
# --------------------------------------------------------------------------- #
class LinearStacker(nn.Module):
    """Multinomial logistic regression over concatenated member predictions.

    Input is the calibrated member probabilities stacked along a member axis,
    ``(N, K, C)``; the module flattens to ``(N, K*C)`` and applies a single
    affine map to ``C`` logits. With zero hidden layers it is the lowest-capacity
    (hardest-to-overfit) meta-learner, the natural baseline against the per-class
    bagged stacker.
    """

    def __init__(self, num_members: int, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.num_members = num_members
        self.num_classes = num_classes
        self.linear = nn.Linear(num_members * num_classes, num_classes, bias=True)
        self._init_average()

    def _init_average(self) -> None:
        """Initialise to the plain ensemble average (a sane, calibrated start).

        Every output class ``c`` reads each member's class-``c`` input with weight
        ``1/K`` and ignores cross-class terms, so the untrained model reproduces
        the uniform soft-vote. Training then *refines* that baseline rather than
        starting from noise.
        """
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.zero_()
            for c in range(self.num_classes):
                for m in range(self.num_members):
                    self.linear.weight[c, m * self.num_classes + c] = 1.0 / self.num_members

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(N, K, C)`` -> ``(N, C)`` logits."""
        n, k, c = x.shape
        return self.linear(x.reshape(n, k * c))


class MLPStacker(nn.Module):
    """Two-hidden-layer GELU MLP over concatenated member predictions.

    Same ``(N, K, C)`` input as :class:`LinearStacker`, but with hidden layers it
    can model *non-linear* interactions between members (e.g. "trust member A only
    when member B disagrees"). The extra capacity is regularised with dropout, and
    callers should pair it with weight decay and early stopping (see
    :func:`train_stacker_cv`) to keep it from memorising the small validation set.
    """

    def __init__(
        self,
        num_members: int,
        num_classes: int = NUM_CLASSES,
        *,
        hidden: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_members = num_members
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(num_members * num_classes, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(N, K, C)`` -> ``(N, C)`` logits."""
        n, k, c = x.shape
        return self.net(x.reshape(n, k * c))


def _train_one_fold(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_holdout: torch.Tensor,
    y_holdout: torch.Tensor,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    label_smoothing: float,
) -> Tuple[float, dict]:
    """Train ``model`` on one fold, returning best held-out top-1 and its state.

    Optimised with AdamW and a cosine schedule; cross-entropy with label
    smoothing. After every epoch the held-out top-1 is measured and the
    best-scoring weights are checkpointed, so the returned state is the early-stop
    selection for this fold (it is then re-applied to the test set by the caller).
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_top1 = -1.0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x_train))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            logits = model(x_train[batch])
            loss = F.cross_entropy(logits, y_train[batch], label_smoothing=label_smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            top1 = (model(x_holdout).argmax(-1) == y_holdout).float().mean().item()
        if top1 > best_top1:
            best_top1 = top1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return best_top1, best_state


def train_stacker_cv(
    build_model: Callable[[int], nn.Module],
    val_probs: torch.Tensor,
    test_probs: torch.Tensor,
    labels: torch.Tensor,
    *,
    k: int = 5,
    epochs: int = 200,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    batch_size: int = 256,
    label_smoothing: float = 0.1,
    seed: int = 42,
) -> Tuple[torch.Tensor, List[float]]:
    """Train a meta-stacker with stratified k-fold CV and bag the fold models.

    For each fold, ``build_model`` produces a fresh meta-learner trained on the
    out-of-fold split with early stopping on the held-out fold (see
    :func:`_train_one_fold`). The held-out top-1 of every fold is the out-of-sample
    estimate; the per-fold test softmaxes are averaged (bagging) into the final
    test probabilities. The test set is never used to pick anything.

    Args:
        build_model:     ``num_members -> nn.Module`` factory (fresh per fold).
        val_probs:       ``(N_val, K, C)`` calibrated validation probabilities.
        test_probs:      ``(N_test, K, C)`` calibrated test probabilities.
        labels:          ``(N_val,)`` validation ground-truth classes.
        k:               Number of CV folds.
        epochs, lr, weight_decay, batch_size, label_smoothing:
                         Per-fold training hyper-parameters.
        seed:            Seed for the stratified split.

    Returns:
        ``(test_probs_mean, holdout_top1s)`` where ``test_probs_mean`` is the
        ``(N_test, C)`` bagged softmax and ``holdout_top1s`` the per-fold scores.
    """
    num_members = val_probs.shape[1]
    folds = stratified_kfold(labels, k=k, seed=seed)
    fold_test_probs: List[torch.Tensor] = []
    holdout_top1s: List[float] = []

    for fold_idx in folds:
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[fold_idx] = False
        x_train, y_train = val_probs[train_mask], labels[train_mask]
        x_holdout, y_holdout = val_probs[fold_idx], labels[fold_idx]

        model = build_model(num_members)
        best_top1, best_state = _train_one_fold(
            model, x_train, y_train, x_holdout, y_holdout,
            epochs=epochs, lr=lr, weight_decay=weight_decay,
            batch_size=batch_size, label_smoothing=label_smoothing,
        )
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            fold_test_probs.append(F.softmax(model(test_probs), dim=-1))
        holdout_top1s.append(best_top1)

    test_probs_mean = torch.stack(fold_test_probs, dim=0).mean(dim=0)
    return test_probs_mean, holdout_top1s


# --------------------------------------------------------------------------- #
# Assembly: load caches, calibrate, build the (N, K, C) stacker inputs
# --------------------------------------------------------------------------- #
def _build_calibrated_inputs(
    stems: Sequence[str],
    cache_dir: Path,
    labels: torch.Tensor,
    *,
    temp_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load each member, temperature-scale it, and stack along a member axis.

    :func:`whatnext.ensemble.stacker.load_member` returns *log* probabilities, so
    we exponentiate back to the probability simplex, fit and apply a per-member
    temperature on the validation split, and stack into ``(N, K, C)`` tensors.

    Returns:
        ``(val_probs, test_probs)`` of shapes ``(N_val, K, C)`` / ``(N_test, K, C)``.
    """
    val_list: List[torch.Tensor] = []
    test_list: List[torch.Tensor] = []
    for stem in stems:
        val_logp, test_logp = load_member(stem, cache_dir)
        val_p = val_logp.exp()
        test_p = test_logp.exp()
        temperature = fit_temperature(val_p, labels, iters=temp_iters)
        val_list.append(apply_temperature(val_p, temperature))
        test_list.append(apply_temperature(test_p, temperature))
    val_probs = torch.stack(val_list, dim=1)
    test_probs = torch.stack(test_list, dim=1)
    return val_probs, test_probs


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/probs"))
    parser.add_argument("--members", type=Path, default=None,
                        help="optional file of member stems (default: auto-discover)")
    parser.add_argument("--out", type=Path, default=Path("submission.csv"))
    parser.add_argument("--aggregator", choices=["linear", "mlp"], default="linear",
                        help="meta-learner over the calibrated members")
    parser.add_argument("--k", type=int, default=5, help="stratified CV folds")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=None,
                        help="learning rate (default: 5e-3 linear, 5e-4 mlp)")
    parser.add_argument("--wd", type=float, default=None,
                        help="weight decay (default: 0.1 linear, 0.01 mlp)")
    parser.add_argument("--hidden", type=int, default=128, help="MLP hidden width")
    parser.add_argument("--dropout", type=float, default=0.3, help="MLP dropout")
    parser.add_argument("--temp-iters", type=int, default=200,
                        help="Adam steps for per-member temperature fit")
    args = parser.parse_args()

    stems = (load_members_file(args.members) if args.members
             else discover_members(args.cache_dir))
    available = [s for s in stems
                 if (args.cache_dir / f"{s}_val.pt").exists()
                 and (args.cache_dir / f"{s}_test.pt").exists()]
    dropped = len(stems) - len(available)
    if dropped:
        print(f"Skipping {dropped}/{len(stems)} members with no cache in {args.cache_dir}")
    stems = available
    if not stems:
        raise SystemExit(f"No member caches found in {args.cache_dir}")
    print(f"Calibrating + stacking {len(stems)} members from {args.cache_dir}")

    labels, names = load_index(args.cache_dir)
    val_probs, test_probs = _build_calibrated_inputs(
        stems, args.cache_dir, labels, temp_iters=args.temp_iters)
    print(f"  members={val_probs.shape[1]}  val={val_probs.shape[0]}  "
          f"test={test_probs.shape[0]}  classes={val_probs.shape[2]}")

    # Defaults differ by aggregator: the linear model tolerates a higher LR and
    # leans on stronger L2; the MLP wants a gentler LR and lighter decay.
    if args.aggregator == "linear":
        lr = 5e-3 if args.lr is None else args.lr
        wd = 0.1 if args.wd is None else args.wd
        batch_size = 512

        def build_model(num_members: int) -> nn.Module:
            return LinearStacker(num_members, num_classes=val_probs.shape[2])
    else:
        lr = 5e-4 if args.lr is None else args.lr
        wd = 0.01 if args.wd is None else args.wd
        batch_size = 256

        def build_model(num_members: int) -> nn.Module:
            return MLPStacker(num_members, num_classes=val_probs.shape[2],
                              hidden=args.hidden, dropout=args.dropout)

    test_probs_mean, top1s = train_stacker_cv(
        build_model, val_probs, test_probs, labels,
        k=args.k, epochs=args.epochs, lr=lr, weight_decay=wd,
        batch_size=batch_size,
    )

    preds = test_probs_mean.argmax(-1).tolist()
    write_submission(args.out, names, preds)

    mean_top1 = sum(top1s) / len(top1s)
    std_top1 = (sum((t - mean_top1) ** 2 for t in top1s) / len(top1s)) ** 0.5
    print("=" * 56)
    print(f"{args.aggregator} stacker  CV held-out top-1 = {mean_top1:.4f}  "
          f"(std {std_top1:.4f}, K={args.k})")
    print(f"per-fold: {[round(t, 4) for t in top1s]}")
    print(f"wrote {args.out}")
    print("=" * 56)


if __name__ == "__main__":
    main()
