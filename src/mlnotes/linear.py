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


class LinearRegression:
    """Least squares linear regression.

    Parameters
    ----------
    method:
        ``"normal_equation"`` (default) or ``"gd"``.
    fit_intercept:
        Prepend a constant feature so the model can learn a bias term.
    learning_rate, n_iters, tol:
        Only used when ``method="gd"``.  Training stops early once the change
        in mean squared error drops below ``tol``.

    Attributes
    ----------
    coef_:
        One weight per input feature.
    intercept_:
        Learned bias (``0.0`` when ``fit_intercept=False``).
    loss_history_:
        Mean squared error after every gradient descent step.
    n_iter_:
        Number of gradient descent steps actually taken.
    """

    def __init__(
        self,
        method: str = "normal_equation",
        fit_intercept: bool = True,
        learning_rate: float = 0.05,
        n_iters: int = 2000,
        tol: float = 1e-12,
    ) -> None:
        if method not in ("normal_equation", "gd"):
            raise ValueError("method must be 'normal_equation' or 'gd'")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_iters < 1:
            raise ValueError("n_iters must be at least 1")
        self.method = method
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.tol = tol
        self.coef_: Vector = []
        self.intercept_: float = 0.0
        self.loss_history_: Vector = []
        self.n_iter_: int = 0

    # -- helpers ---------------------------------------------------------
    def _fit_bias(self, coef: Vector) -> None:
        if self.fit_intercept:
            self.intercept_ = coef[0]
            self.coef_ = coef[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = list(coef)

    def _fit_normal_equation(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> None:
        design = _design_matrix(X, self.fit_intercept)
        targets = as_vector(y)
        if len(design) != len(targets):
            raise ValueError("X and y must have the same number of rows")
        gram, moment = _matmul_transpose(design, targets)
        self._fit_bias(solve_linear_system(gram, moment))

    def _fit_gradient_descent(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> None:
        design = _design_matrix(X, self.fit_intercept)
        targets = as_vector(y)
        if len(design) != len(targets):
            raise ValueError("X and y must have the same number of rows")
        n_samples, width = len(design), len(design[0])
        weights = [0.0] * width
        history: Vector = []
        previous = float("inf")
        iterations = 0
        for step in range(self.n_iters):
            errors = [
                sum(d * w for d, w in zip(row, weights)) - target
                for row, target in zip(design, targets)
            ]
            loss = sum(error * error for error in errors) / n_samples
            history.append(loss)
            gradient = [
                2 * sum(error * row[j] for error, row in zip(errors, design)) / n_samples
                for j in range(width)
            ]
            weights = [w - self.learning_rate * g for w, g in zip(weights, gradient)]
            iterations = step + 1
            if abs(previous - loss) < self.tol:
                break
            previous = loss
        self.n_iter_ = iterations
        self.loss_history_ = history
        self._fit_bias(weights)

    # -- public API ------------------------------------------------------
    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "LinearRegression":
        """Fit the model and return ``self``."""
        if self.method == "normal_equation":
            self.loss_history_ = []
            self.n_iter_ = 0
            self._fit_normal_equation(X, y)
        else:
            self._fit_gradient_descent(X, y)
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> Vector:
        """Predict a target for every row of ``X``."""
        if not self.coef_:
            raise ValueError("model is not fitted yet, call fit() first")
        rows = as_matrix(X)
        if len(rows[0]) != len(self.coef_):
            raise ValueError(
                f"expected {len(self.coef_)} features, got {len(rows[0])}"
            )
        return [
            self.intercept_ + sum(value * weight for value, weight in zip(row, self.coef_))
            for row in rows
        ]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        """R² of the predictions for ``X`` against ``y``."""
        return r2_metric(as_vector(y), self.predict(X))

    # Explicit spelling of :meth:`score`, handy when the R² value appears in
    # a results table and you want the name to say so.
    def r2(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        """Alias of :meth:`score` returning the coefficient of determination."""
        return self.score(X, y)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"LinearRegression(method={self.method!r}, "
            f"fit_intercept={self.fit_intercept}, coef_={self.coef_!r}, "
            f"intercept_={self.intercept_!r})"
        )
