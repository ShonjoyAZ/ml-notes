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


def solve_linear_system(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Vector:
    """Solve ``A x = b`` by Gaussian elimination with partial pivoting.

    Raises ``ValueError`` when the system is singular (or numerically
    indistinguishable from singular).
    """
    size = len(matrix)
    if size == 0:
        raise ValueError("matrix must not be empty")
    if len(vector) != size:
        raise ValueError("matrix and vector sizes differ")
    augmented: Matrix = []
    for row, value in zip(matrix, vector):
        if len(row) != size:
            raise ValueError("matrix must be square")
        augmented.append([float(cell) for cell in row] + [float(value)])

    for column in range(size):
        pivot_row = max(range(column, size), key=lambda r: abs(augmented[r][column]))
        pivot = augmented[pivot_row][column]
        if abs(pivot) < 1e-12:
            raise ValueError("matrix is singular or numerically unstable")
        if pivot_row != column:
            augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]
        pivot = augmented[column][column]
        for row in range(column + 1, size):
            factor = augmented[row][column] / pivot
            if factor == 0.0:
                continue
            for col in range(column, size + 1):
                augmented[row][col] -= factor * augmented[column][col]

    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        total = augmented[row][size]
        for col in range(row + 1, size):
            total -= augmented[row][col] * solution[col]
        solution[row] = total / augmented[row][row]
    return solution


def _design_matrix(X: Sequence[Sequence[float]], fit_intercept: bool) -> Matrix:
    rows = as_matrix(X)
    if fit_intercept:
        return [[1.0, *row] for row in rows]
    return rows


def _matmul_transpose(design: Matrix, targets: Vector) -> tuple[Matrix, Vector]:
    """Return ``(X^T X, X^T y)`` for the normal equations."""
    width = len(design[0])
    gram: Matrix = [[0.0] * width for _ in range(width)]
    moment: Vector = [0.0] * width
    for row, target in zip(design, targets):
        for i in range(width):
            moment[i] += row[i] * target
            for j in range(width):
                gram[i][j] += row[i] * row[j]
    return gram, moment


