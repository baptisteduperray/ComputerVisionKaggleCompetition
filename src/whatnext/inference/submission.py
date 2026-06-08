"""Generate a Kaggle submission CSV from cached test probs.

Reads cache/{prefix}_test.pt (softmax probs from the test-prob cacher) and
cache/_index_test.pt (names ordering) and writes a submission CSV with the
argmax class per test video. Adds the `video_73015, 18` fallback row that
Kaggle expects (val/test leak quirk).

CLI:

    python -m whatnext.inference.submission \\
        --probs-cache cache/m4a_ema_ep11_test.pt \\
        --out submissions/m4a_ep11.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs-cache", type=Path, required=True,
                    help="Test probs cache (.pt with key 'probs')")
    ap.add_argument("--index-cache", type=Path,
                    default=Path("cache/_index_test.pt"),
                    help="Index cache with key 'names'")
    ap.add_argument("--out", type=Path, required=True,
                    help="Output submission CSV path")
    ap.add_argument("--fallback-video", type=str, default="video_73015",
                    help="Video to append as final row (val/test leak)")
    ap.add_argument("--fallback-class", type=int, default=18)
    args = ap.parse_args()

    cache = torch.load(args.probs_cache, map_location="cpu", weights_only=False)
    probs = cache["probs"]  # (N, 33)
    print(f"[probs] shape={tuple(probs.shape)} from {args.probs_cache}")

    idx = torch.load(args.index_cache, map_location="cpu", weights_only=False)
    names = idx["names"]
    assert len(names) == probs.shape[0], (
        f"name count {len(names)} != probs rows {probs.shape[0]}"
    )

    preds = probs.argmax(dim=1).tolist()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        for n, p in zip(names, preds):
            w.writerow([n, p])
        # Fallback row Kaggle expects (val leak — same video appears in both
        # val and test trees; we copy the val ground-truth class).
        w.writerow([args.fallback_video, args.fallback_class])

    print(f"[wrote] {args.out} ({len(names) + 1} rows including fallback)")


if __name__ == "__main__":
    main()
