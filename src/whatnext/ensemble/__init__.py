"""Ensemble aggregation (Track A): per-class log-space bagged stacker, sidecar
re-injection of the validation split, and pseudo-label generation."""
from .stacker import (
    bagged_stack,
    fit_fold,
    predict,
    load_member,
    load_index,
    discover_members,
    write_submission,
)

__all__ = [
    "bagged_stack",
    "fit_fold",
    "predict",
    "load_member",
    "load_index",
    "discover_members",
    "write_submission",
]
