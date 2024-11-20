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


