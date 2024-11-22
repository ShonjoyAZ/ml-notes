"""Ordinary least squares regression on plain nested lists.

Two solvers are available:

``method="normal_equation"``
    Solves ``(X^T X) w = X^T y`` with Gaussian elimination and partial
    pivoting.  Exact for well conditioned data and needs a single pass.

``method="gd"``
    Batch gradient descent on the mean squared error.  Slower but scales to
    wide data and gives you ``loss_history_`` to plot.
"""

from __future__ import annotations

from typing import Sequence

from .metrics import r2 as r2_metric

__all__ = ["LinearRegression", "solve_linear_system"]

Matrix = list[list[float]]
Vector = list[float]


def as_matrix(X: Sequence[Sequence[float]]) -> Matrix:
    """Validate ``X`` and copy it into ``list[list[float]]``."""
    rows = [list(row) for row in X]
    if not rows:
        raise ValueError("X must contain at least one row")
    width = len(rows[0])
    if width == 0:
        raise ValueError("X rows must contain at least one feature")
    for index, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(
                f"ragged X: row 0 has {width} features, row {index} has {len(row)}"
            )
    return [[float(value) for value in row] for row in rows]


def as_vector(y: Sequence[float]) -> Vector:
    """Validate ``y`` as a non-empty one dimensional sequence of floats."""
    values = [float(value) for value in y]
    if not values:
        raise ValueError("y must contain at least one value")
    return values


