"""Evaluation metrics implemented with the Python standard library only.

Every function takes plain sequences (lists, tuples or generators are not
accepted -- convert once with ``list``) and returns a Python ``float`` or
``int``.  All functions validate their inputs so a shape mistake surfaces as a
clear ``ValueError`` instead of a silently wrong number.
"""

from __future__ import annotations

from typing import Sequence

__all__ = [
    "accuracy",
    "confusion_matrix",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "mse",
    "rmse",
    "mae",
    "r2",
    "r2_score",
]


