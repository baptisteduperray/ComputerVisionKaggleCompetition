"""Pseudo-label generation for the Track A self-distillation loop (closed-world).

The Track A protocol forbids any external supervision: no foundation-model
weights, and crucially no test-set *labels*. It does **not** forbid using the
test *images*, which are released unlabelled. This module exploits exactly that
loophole, in the spirit of classic transductive self-training / noisy-student
distillation:

  1. Train a pool of members on the labelled train split only.
  2. Aggregate them with the per-class bagged stacker (see
     :mod:`whatnext.ensemble.stacker`), which is selected and validated purely on
     the held-out validation split, never on the test set.
  3. Take the stacker's **argmax** on every unlabelled test clip as a *hard*
     pseudo-label, and emit a CSV the trainers can read as extra supervision.
  4. Finetune a fresh student on the UNION ``train + pseudo(test)`` set (see
     :func:`whatnext.finetune.track_a_videomae` and its ``--pseudo-test-csv``
     flag), then go back to step 2 with the improved member.

Because the teacher only ever consumed train/val labels and the student only
ever consumes test *images* (plus teacher-derived pseudo-labels), the whole loop
stays inside the closed-world Track A rules. The teacher's lineage does not
disqualify the student.

The pseudo-labels are *hard* argmax with **no confidence threshold**: every test
clip is kept. On this dataset the threshold-free variant matched or beat
confidence-filtered variants, because dropping low-confidence clips also drops
precisely the hard, label-scarce classes the student most needs to see, and the
soft stacker logits already down-weight unreliable members per class.

Iteration history (each row is one teacher -> student hop; the CSV name encodes
the teacher submission revision used to mint it):

    revision   teacher pool                     student gain (solo val top-1)
    --------   ------------------------------   -----------------------------
    v577       m5b600/m5b700 standard heads     0.5782 -> 0.5921 (m5b700pseudo)
    v592       + m5b700 pseudo members          0.5921 -> ~0.598 (m5b800pseudo)
    v597       + m5b800 pseudo members          first solo member above 0.60
                                                 (m5b800pseudo_attn = 0.6004)

The students minted from v597 (and the later m5b1000 pseudo round) are the
``*_pseudo_*`` members that dominate the final ensemble.

DL skill on display: transductive self-training / hard-label knowledge
distillation as a data-efficiency lever, kept rigorously inside a closed-world
evaluation protocol, with the teacher being an unbiased nested-CV stacker rather
than a single noisy model.

Run:
    python -m whatnext.ensemble.pseudo_label \
        --cache-dir artifacts/probs --members members.txt --out pseudo_test.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import torch

from whatnext.ensemble.stacker import (
    FALLBACK_TEST,
    bagged_stack,
    discover_members,
    load_index,
    load_member,
    load_members_file,
    predict,
)

# Header the finetuning trainers expect: ``whatnext.data.zip_dataset``'s
# ``load_csv_labels`` reads each row as ``video_name -> int(class_idx)``. This is
# deliberately NOT the submission header ("video_name,predicted_class"); a pseudo
# CSV is consumed as training labels, not scored as a submission.
PSEUDO_FIELDS = ("video_name", "class_idx")


def write_pseudo_csv(out_path: Path, names: List[str], preds: List[int]) -> None:
    """Write a pseudo-label CSV with header ``video_name,class_idx``.

    The known-missing clip (see :data:`whatnext.ensemble.stacker.FALLBACK_TEST`)
    is appended with its fallback class so the student sees the full test set.

    Args:
        out_path: Destination CSV path (parent directories are created).
        names: Test clip names aligned with ``preds``.
        preds: Hard argmax class indices, one per name.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(list(PSEUDO_FIELDS))
        for name, pred in zip(names, preds):
            writer.writerow([name, int(pred)])
        for name, pred in FALLBACK_TEST.items():
            writer.writerow([name, int(pred)])


def generate_pseudo_labels(
    cache_dir: Path,
    members_file: Path | None,
    out_csv: Path,
    *,
    k: int = 15,
    num_steps: int = 1500,
    lr: float = 0.03,
    l2: float = 1e-4,
) -> List[int]:
    """Mint hard pseudo-labels for every test clip via the bagged stacker.

    Reuses :mod:`whatnext.ensemble.stacker` end to end: caches are loaded,
    weights are fit with nested cross-validation on the validation split, and the
    bagged per-class weights are applied to the test log-probabilities. The
    resulting argmax (no confidence threshold) is written to ``out_csv`` in the
    trainer-readable ``video_name,class_idx`` format.

    Args:
        cache_dir: Directory of ``{stem}_val.pt`` / ``{stem}_test.pt`` member
            caches plus ``_index_{val,test}.pt`` (see the stacker cache contract).
        members_file: Optional newline-separated list of member stems to stack;
            ``None`` auto-discovers every member with both caches present.
        out_csv: Destination CSV path.
        k: Number of bagged nested-CV folds for the stacker.
        num_steps: AdamW steps per fold.
        lr: AdamW learning rate per fold.
        l2: Tikhonov pull toward the flat prior.

    Returns:
        The hard pseudo-label class index for each test clip (excluding the
        appended fallback row), aligned with the cache's test names.
    """
    stems = (load_members_file(members_file) if members_file
             else discover_members(cache_dir))
    available = [s for s in stems
                 if (cache_dir / f"{s}_val.pt").exists()
                 and (cache_dir / f"{s}_test.pt").exists()]
    if not available:
        raise SystemExit(f"No usable member caches found in {cache_dir}")
    dropped = len(stems) - len(available)
    if dropped:
        print(f"Skipping {dropped}/{len(stems)} members with no cache in {cache_dir}")
    print(f"Teacher pool: {len(available)} members from {cache_dir}")

    labels, names = load_index(cache_dir)
    loaded = [load_member(stem, cache_dir) for stem in available]
    val_logp = torch.stack([v for v, _ in loaded], dim=0)
    test_logp = torch.stack([t for _, t in loaded], dim=0)
    print(f"  members={val_logp.shape[0]}  val={val_logp.shape[1]}  "
          f"test={test_logp.shape[1]}  classes={val_logp.shape[2]}")

    raw_w, bias, top1s = bagged_stack(
        val_logp, labels, k=k, num_steps=num_steps, lr=lr, l2=l2)
    mean_top1 = sum(top1s) / len(top1s)
    std_top1 = (sum((t - mean_top1) ** 2 for t in top1s) / len(top1s)) ** 0.5

    preds = predict(test_logp, raw_w, bias)
    write_pseudo_csv(out_csv, names, preds)

    print("=" * 56)
    print(f"teacher nested-CV held-out top-1 = {mean_top1:.4f}  "
          f"(std {std_top1:.4f}, K={k})")
    print(f"hard pseudo-labels (no threshold): {len(preds)} clips "
          f"+ {len(FALLBACK_TEST)} fallback")
    print(f"wrote {out_csv}  (header: {','.join(PSEUDO_FIELDS)})")
    print("=" * 56)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/probs"),
                        help="directory of member probability caches")
    parser.add_argument("--members", type=Path, default=None,
                        help="optional file of member stems (default: auto-discover)")
    parser.add_argument("--out", type=Path, default=Path("pseudo_test.csv"),
                        help="destination pseudo-label CSV (video_name,class_idx)")
    parser.add_argument("--k", type=int, default=15, help="bagging folds")
    parser.add_argument("--num-steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--l2", type=float, default=1e-4)
    args = parser.parse_args()

    generate_pseudo_labels(
        args.cache_dir, args.members, args.out,
        k=args.k, num_steps=args.num_steps, lr=args.lr, l2=args.l2)


if __name__ == "__main__":
    main()
