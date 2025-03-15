"""Feature scaling, splitting, encoding and imputation on plain lists."""

from __future__ import annotations

import math
import random
from typing import Sequence

from .linear import as_matrix

__all__ = [
    "StandardScaler",
    "MinMaxScaler",
    "train_test_split",
    "one_hot",
    "impute_mean",
]


def _column_count(rows: list[list[float]]) -> int:
    return len(rows[0])


def _columns(rows: list[list[float]]) -> list[list[float]]:
    """Transpose rows into per-feature columns."""
    width = _column_count(rows)
    return [[row[j] for row in rows] for j in range(width)]


