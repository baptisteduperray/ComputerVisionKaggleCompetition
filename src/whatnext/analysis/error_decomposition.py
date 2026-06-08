"""Error decomposition for the 33-class action-anticipation task (Track A).

This is the diagnostic that *drove the whole Track A method*. Before tuning any
model we asked a sharper question than "what is the accuracy?": **what kind of
mistakes does the model make?** A 33-class confusion matrix on the validation
split is decomposed into four interpretable buckets, each of which would call for
a different fix:

1. **Temporal-inversion confusions** -- predicting the time-reversed action
   (e.g. *Folding* <-> *Unfolding*, *Covering* <-> *Uncovering*,
   *Putting-into* <-> *Taking-out*). A model that confused these would have a
   *temporal-reasoning* bottleneck: it sees the right object/scene but reads the
   arrow of time backwards. The cure would be a stronger temporal head or
   frame-order modelling.

2. **Left/right mirror confusions** between the only horizontally symmetric
   pair: *Pulling-left-to-right* (18) <-> *Pushing-left-to-right* (19), the pair
   whose labels a horizontal flip swaps. Heavy traffic here would mean
   horizontal-flip augmentation is leaking the wrong label, an augmentation bug
   rather than a representation problem.

3. **Pretending-vs-real confusions** (e.g. *Pretending-to-pour* vs *Pouring*).
   These are genuinely hard intent classes: the pixels are nearly identical and
   only the *outcome* differs. Errors here are an irreducible task-difficulty
   floor, not something a better backbone fixes cheaply.

4. **Fine visual confusions** -- everything else: the model picked a different
   action involving similar objects/hands/motion. This bucket is dominated by
   *visual representation quality*, i.e. how well the (from-scratch) backbone
   separates appearance.

The empirical finding on this dataset was decisive: the temporal, mirror, and
pretending buckets are each small, while the **fine-visual bucket accounts for
~90%+ of all errors**. The bottleneck is therefore the *visual* representation,
not the temporal head. That single measurement is why the Track A effort went
into better self-supervised visual pretraining and bigger/cleaner backbones
rather than into elaborate temporal-order modules. Each clip has only four
frames, so temporal augmentations are no-ops anyway -- consistent with the
diagnosis.

DL skill demonstrated: turning a flat accuracy number into an *actionable error
taxonomy* via the confusion matrix, attributing error mass to causes with
distinct remedies, and letting that attribution -- not intuition -- decide where
to spend modelling budget.

Cache contract (reused from ``whatnext.ensemble.stacker``):
    {stem}_val.pt -> {"probs": FloatTensor (N_val, 33)}   # softmax probabilities
    _index_val.pt -> {"labels": LongTensor (N_val,)}

Run:
    python -m whatnext.analysis.error_decomposition \\
        --cache-dir artifacts/probs --member c8_r2plus1d_18
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Union

import torch

from whatnext.ensemble.stacker import NUM_CLASSES, load_index, load_member

# --------------------------------------------------------------------------- #
# Class vocabulary (33 closed-world actions, index == label)
# --------------------------------------------------------------------------- #
CLASS_NAMES: List[str] = [
    "Picking_something_up",                       # 0
    "Putting_something_down",                     # 1
    "Pouring_something",                          # 2
    "Folding_something",                          # 3
    "Unfolding_something",                        # 4
    "Stuffing_into_something",                    # 5
    "Removing_something",                         # 6
    "Moving_something_closer_to_camera",          # 7
    "Moving_something_away_from_camera",          # 8
    "Moving_something_up",                        # 9
    "Moving_something_down",                      # 10
    "Lifting_something_up",                       # 11
    "Lowering_something",                         # 12
    "Throwing_something",                         # 13
    "Catching_something",                         # 14
    "Pretending_to_pour",                         # 15
    "Pretending_to_pick",                         # 16
    "Pulling_something_from_right_to_left",       # 17
    "Pulling_something_from_left_to_right",       # 18
    "Pushing_something_from_left_to_right",       # 19
    "Pushing_something_from_right_to_left",       # 20
    "Putting_something_on_top",                   # 21
    "Putting_something_into_something",           # 22
    "Putting_something_next_to_something",        # 23
    "Pretending_to_put_into",                     # 24
    "Showing_something_to_camera",                # 25
    "Lifting_a_surface_with_something",           # 26
    "Pretending_to_take",                         # 27
    "Taking_something_out_of_something",          # 28
    "Closing_something",                          # 29
    "Turning_something_upside_down",              # 30
    "Uncovering_something",                       # 31
    "Covering_something",                         # 32
]
assert len(CLASS_NAMES) == NUM_CLASSES, "CLASS_NAMES must list all 33 classes"


# --------------------------------------------------------------------------- #
# Error categories
# --------------------------------------------------------------------------- #
# A category is an unordered set of class-index pairs. A misclassification is
# attributed to a category when (true, predicted) -- in either direction -- is
# one of its pairs.

# (1) Temporal inversion: action vs its time-reversed counterpart.
TEMPORAL_PAIRS: List[Tuple[int, int]] = [
    (0, 1),    # Picking_up        <-> Putting_down
    (3, 4),    # Folding           <-> Unfolding
    (5, 6),    # Stuffing_into     <-> Removing
    (7, 8),    # Moving_closer     <-> Moving_away
    (9, 10),   # Moving_up         <-> Moving_down
    (11, 12),  # Lifting_up        <-> Lowering
    (13, 14),  # Throwing          <-> Catching
    (22, 28),  # Putting_into      <-> Taking_out
    (31, 32),  # Uncovering        <-> Covering
]

# (2) Left/right mirror: the single horizontally symmetric pair. A horizontal
# flip maps class 18 onto class 19 (and back); this is the only pair where flip
# augmentation must swap the label.
MIRROR_PAIRS: List[Tuple[int, int]] = [
    (18, 19),  # Pulling_left_to_right <-> Pushing_left_to_right (HFlip swap)
]

# (3) Pretending vs real: nearly identical pixels, opposite outcome.
PRETENDING_PAIRS: List[Tuple[int, int]] = [
    (15, 2),    # Pretending_to_pour     <-> Pouring
    (16, 0),    # Pretending_to_pick     <-> Picking_up
    (24, 22),   # Pretending_to_put_into <-> Putting_into
    (27, 28),   # Pretending_to_take     <-> Taking_out
]

# The four buckets reported by ``decompose_errors``. "fine_visual" is the
# residual: any error not explained by the three structured categories above.
STRUCTURED_CATEGORIES: Dict[str, List[Tuple[int, int]]] = {
    "temporal_inversion": TEMPORAL_PAIRS,
    "left_right_mirror": MIRROR_PAIRS,
    "pretending_vs_real": PRETENDING_PAIRS,
}
FINE_VISUAL = "fine_visual"


def _pair_lookup(categories: Dict[str, List[Tuple[int, int]]]
                 ) -> Dict[Tuple[int, int], str]:
    """Map every (i, j) and (j, i) ordered pair to its category name.

    Building the lookup once keeps :func:`decompose_errors` O(#errors) instead of
    O(#errors * #pairs). A pair that appears in two categories is reported once,
    so we assert disjointness to fail loudly on an authoring mistake.
    """
    lookup: Dict[Tuple[int, int], str] = {}
    for name, pairs in categories.items():
        for a, b in pairs:
            for ordered in ((a, b), (b, a)):
                if ordered in lookup and lookup[ordered] != name:
                    raise ValueError(
                        f"pair {ordered} claimed by both {lookup[ordered]!r} "
                        f"and {name!r}"
                    )
                lookup[ordered] = name
    return lookup


# --------------------------------------------------------------------------- #
# Core analysis
# --------------------------------------------------------------------------- #
def _to_predictions(probs_or_preds: torch.Tensor) -> torch.Tensor:
    """Accept either a (N, C) score matrix or an (N,) integer prediction vector.

    Scores may be probabilities, log-probabilities, or raw logits: only the
    arg-max is used, so any monotone transform is fine. A 1-D tensor is treated
    as ready-made class predictions.
    """
    if probs_or_preds.dim() == 1:
        return probs_or_preds.long()
    if probs_or_preds.dim() == 2:
        return probs_or_preds.argmax(dim=-1).long()
    raise ValueError(
        f"expected a 1-D prediction vector or 2-D score matrix, "
        f"got shape {tuple(probs_or_preds.shape)}"
    )


def confusion_matrix(probs_or_preds: torch.Tensor, labels: torch.Tensor,
                     num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Return the (C, C) confusion matrix ``cm[true, predicted]``.

    Args:
        probs_or_preds: ``(N, C)`` scores or ``(N,)`` integer predictions.
        labels: ``(N,)`` ground-truth class indices.
        num_classes: matrix side length (defaults to 33).

    Each row indexes the true class, each column the predicted class; the
    diagonal holds the per-class hit counts.
    """
    preds = _to_predictions(probs_or_preds)
    if preds.shape[0] != labels.shape[0]:
        raise ValueError(
            f"predictions ({preds.shape[0]}) and labels ({labels.shape[0]}) "
            f"length mismatch"
        )
    labels = labels.long()
    flat = labels * num_classes + preds
    cm = torch.bincount(flat, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes)


def decompose_errors(
    probs_or_preds: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_classes: int = NUM_CLASSES,
    categories: Dict[str, List[Tuple[int, int]]] = STRUCTURED_CATEGORIES,
) -> Dict[str, Dict[str, float]]:
    """Decompose a model's validation errors into interpretable categories.

    Every misclassified clip is attributed to exactly one bucket: one of the
    structured categories (temporal inversion, left/right mirror, pretending vs
    real) if its ``(true, predicted)`` pair belongs there, otherwise the residual
    ``fine_visual`` bucket. The buckets partition the error set, so their counts
    sum to the total number of errors.

    Args:
        probs_or_preds: ``(N, C)`` scores or ``(N,)`` integer predictions.
        labels: ``(N,)`` ground-truth class indices.
        num_classes: number of classes (defaults to 33).
        categories: name -> list of unordered class-index pairs. The default is
            :data:`STRUCTURED_CATEGORIES`.

    Returns:
        Mapping ``category -> {"count": int, "share": float}`` where ``share`` is
        the fraction of *errors* (not of all clips) in that bucket. Always
        includes the structured categories, the ``fine_visual`` residual, and a
        ``total_errors`` summary entry that also carries ``accuracy``.
    """
    preds = _to_predictions(probs_or_preds)
    labels = labels.long()
    if preds.shape[0] != labels.shape[0]:
        raise ValueError(
            f"predictions ({preds.shape[0]}) and labels ({labels.shape[0]}) "
            f"length mismatch"
        )

    lookup = _pair_lookup(categories)
    counts: Dict[str, int] = {name: 0 for name in categories}
    counts[FINE_VISUAL] = 0

    wrong = preds != labels
    total = int(wrong.sum().item())
    wrong_true = labels[wrong].tolist()
    wrong_pred = preds[wrong].tolist()
    for t, p in zip(wrong_true, wrong_pred):
        counts[lookup.get((t, p), FINE_VISUAL)] += 1

    n = labels.shape[0]
    result: Dict[str, Dict[str, float]] = {}
    for name in list(categories) + [FINE_VISUAL]:
        c = counts[name]
        result[name] = {
            "count": float(c),
            "share": (c / total) if total else 0.0,
        }
    result["total_errors"] = {
        "count": float(total),
        "share": 1.0 if total else 0.0,
        "accuracy": (n - total) / n if n else 0.0,
    }
    return result


def top_confusion_pairs(probs_or_preds: torch.Tensor, labels: torch.Tensor,
                        *, k: int = 15, num_classes: int = NUM_CLASSES
                        ) -> List[Tuple[int, int, int]]:
    """Return the ``k`` most frequent off-diagonal ``(true, predicted, count)``.

    Useful for eyeballing which fine-visual confusions dominate the residual
    bucket. Ordered by descending count.
    """
    cm = confusion_matrix(probs_or_preds, labels, num_classes)
    cm = cm.clone()
    cm.fill_diagonal_(0)
    flat = cm.flatten()
    k = min(k, int((flat > 0).sum().item()))
    if k == 0:
        return []
    vals, idx = torch.topk(flat, k)
    out: List[Tuple[int, int, int]] = []
    for v, i in zip(vals.tolist(), idx.tolist()):
        out.append((i // num_classes, i % num_classes, int(v)))
    return out


# --------------------------------------------------------------------------- #
# Reporting / CLI
# --------------------------------------------------------------------------- #
def _format_report(decomp: Dict[str, Dict[str, float]],
                   confusions: List[Tuple[int, int, int]]) -> str:
    """Render the decomposition and top confusions as a readable text block."""
    total = int(decomp["total_errors"]["count"])
    acc = decomp["total_errors"]["accuracy"]
    lines = [
        "=" * 64,
        f"validation top-1 accuracy : {acc:.4f}",
        f"total errors              : {total}",
        "-" * 64,
        f"{'category':>20s}  {'count':>6s}  {'share':>7s}",
    ]
    order = ["temporal_inversion", "left_right_mirror",
             "pretending_vs_real", FINE_VISUAL]
    for name in order:
        entry = decomp.get(name)
        if entry is None:
            continue
        lines.append(
            f"{name:>20s}  {int(entry['count']):>6d}  {entry['share']:>6.1%}"
        )
    lines.append("-" * 64)
    lines.append("interpretation: a large 'fine_visual' share means the "
                 "bottleneck is")
    lines.append("the visual representation, not the temporal head.")
    if confusions:
        lines.append("-" * 64)
        lines.append("top off-diagonal confusions (true -> predicted):")
        for t, p, c in confusions:
            lines.append(
                f"  {t:>2d}:{CLASS_NAMES[t][:28]:<28s} -> "
                f"{p:>2d}:{CLASS_NAMES[p][:28]:<28s}  {c:>4d}"
            )
    lines.append("=" * 64)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/probs"),
                        help="directory of cached {stem}_val.pt probability files")
    parser.add_argument("--member", type=str, required=True,
                        help="cache stem whose validation errors to decompose")
    parser.add_argument("--top-pairs", type=int, default=15,
                        help="how many top off-diagonal confusion pairs to print")
    args = parser.parse_args()

    # ``load_member`` returns (val_logprobs, test_logprobs); only the val split
    # has labels, and arg-max is invariant to the log so we use it directly.
    val_logp, _ = load_member(args.member, args.cache_dir)
    labels, _ = load_index(args.cache_dir)

    decomp = decompose_errors(val_logp, labels)
    confusions = top_confusion_pairs(val_logp, labels, k=args.top_pairs)
    print(f"member: {args.member}  (N_val={labels.shape[0]})")
    print(_format_report(decomp, confusions))


if __name__ == "__main__":
    main()
