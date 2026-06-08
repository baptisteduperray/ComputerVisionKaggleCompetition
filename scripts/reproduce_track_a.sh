#!/usr/bin/env bash
# Reproduce the Track A ensemble result on cached member probabilities (no GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m whatnext.ensemble.stacker \
    --cache-dir artifacts/probs \
    --members  configs/track_a_members.txt \
    --out      submission_track_a.csv
