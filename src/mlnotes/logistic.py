"""Binary logistic regression trained with batch gradient descent."""

from __future__ import annotations

import math
from typing import Sequence

from .linear import as_matrix, as_vector

__all__ = ["LogisticRegression", "sigmoid", "log_loss", "EPSILON"]

#: Probabilities are clipped to this distance from 0 and 1 before taking logs so
#: ``log(0)`` never reaches the loss computation.
EPSILON = 1e-12


def sigmoid(z: float) -> float:
    """Numerically stable logistic function.

    >>> round(sigmoid(0.0), 4)
    0.5
    """
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def log_loss(y_true: Sequence[float], y_proba: Sequence[float]) -> float:
    """Mean binary cross-entropy for probabilities of the positive class."""
    if len(y_true) != len(y_proba):
        raise ValueError(
            f"length mismatch: y_true has {len(y_true)} values, "
            f"y_proba has {len(y_proba)}"
        )
    if not len(y_true):
        raise ValueError("cannot compute a metric over zero samples")
    total = 0.0
    for target, probability in zip(y_true, y_proba):
        clipped = min(max(float(probability), EPSILON), 1.0 - EPSILON)
        total -= target * math.log(clipped) + (1 - target) * math.log(1.0 - clipped)
    return total / len(y_true)


class LogisticRegression:
    """Logistic regression with L2 regularisation and a tunable threshold.

    Parameters
    ----------
    learning_rate:
        Gradient descent step size.
    n_iters:
        Maximum number of full-batch updates.
    threshold:
        Decision boundary on the predicted probability; ``predict`` returns 1
        when ``predict_proba >= threshold``.
    l2:
        L2 penalty strength.  The intercept is never penalised.
    fit_intercept:
        Learn a bias term.
    tol:
        Stop early once the loss improves by less than this.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_iters: int = 1000,
        threshold: float = 0.5,
        l2: float = 0.0,
        fit_intercept: bool = True,
        tol: float = 1e-12,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if n_iters < 1:
            raise ValueError("n_iters must be at least 1")
        if not 0 < threshold < 1:
            raise ValueError("threshold must lie strictly between 0 and 1")
        if l2 < 0:
            raise ValueError("l2 must not be negative")
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.threshold = threshold
        self.l2 = l2
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.coef_: list[float] = []
        self.intercept_: float = 0.0
        self.loss_history_: list[float] = []
        self.n_iter_: int = 0

    # -- internals -------------------------------------------------------
    def _design(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        rows = as_matrix(X)
        if self.fit_intercept:
            return [[1.0, *row] for row in rows]
        return rows

    def _weights(self) -> list[float]:
        return [self.intercept_, *self.coef_]

    def _set_weights(self, weights: list[float]) -> None:
        if self.fit_intercept:
            self.intercept_ = weights[0]
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = list(weights)

    @staticmethod
    def _linear_scores(design: list[list[float]], weights: list[float]) -> list[float]:
        return [sum(value * weight for value, weight in zip(row, weights)) for row in design]

    # -- public API ------------------------------------------------------
    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> "LogisticRegression":
        """Fit weights by minimising the (optionally regularised) log loss."""
        design = self._design(X)
        targets = as_vector(y)
        if len(design) != len(targets):
            raise ValueError("X and y must have the same number of rows")
        invalid = sorted({value for value in targets if value not in (0.0, 1.0)})
        if invalid:
            raise ValueError(f"labels must be 0 or 1, found {invalid!r}")
        n_samples, width = len(design), len(design[0])
        weights = [0.0] * width
        history: list[float] = []
        previous = float("inf")
        iterations = 0
        for step in range(self.n_iters):
            scores = self._linear_scores(design, weights)
            probabilities = [sigmoid(score) for score in scores]
            loss = log_loss(targets, probabilities)
            penalty = 0.0 if self.l2 == 0 else self.l2 * sum(w * w for w in weights)
            history.append(loss + penalty)
            residuals = [p - t for p, t in zip(probabilities, targets)]
            gradient = [
                sum(residual * row[j] for residual, row in zip(residuals, design)) / n_samples
                for j in range(width)
            ]
            if self.l2:
                gradient = [
                    g + (0.0 if (j == 0 and self.fit_intercept) else 2 * self.l2 * w)
                    for j, (g, w) in enumerate(zip(gradient, weights))
                ]
            weights = [w - self.learning_rate * g for w, g in zip(weights, gradient)]
            iterations = step + 1
            if abs(previous - history[-1]) < self.tol:
                break
            previous = history[-1]
        self.n_iter_ = iterations
        self.loss_history_ = history
        self._set_weights(weights)
        return self

    def decision_function(self, X: Sequence[Sequence[float]]) -> list[float]:
        """Raw linear scores before the logistic squash."""
        if not self.coef_:
            raise ValueError("model is not fitted yet, call fit() first")
        rows = as_matrix(X)
        if len(rows[0]) != len(self.coef_):
            raise ValueError(f"expected {len(self.coef_)} features, got {len(rows[0])}")
        return [
            self.intercept_ + sum(value * weight for value, weight in zip(row, self.coef_))
            for row in rows
        ]

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        """Probability of the positive class for each row of ``X``."""
        return [sigmoid(score) for score in self.decision_function(X)]

    def predict(self, X: Sequence[Sequence[float]], threshold: float | None = None) -> list[int]:
        """Hard labels using ``threshold`` (defaults to the fitted value)."""
        cut = self.threshold if threshold is None else threshold
        if not 0 < cut < 1:
            raise ValueError("threshold must lie strictly between 0 and 1")
        return [1 if probability >= cut else 0 for probability in self.predict_proba(X)]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        """Accuracy of the hard labels on ``X``."""
        targets = as_vector(y)
        predictions = self.predict(X)
        if len(targets) != len(predictions):
            raise ValueError("X and y must have the same number of rows")
        return sum(1 for t, p in zip(targets, predictions) if t == p) / len(targets)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"LogisticRegression(threshold={self.threshold}, "
            f"coef_={self.coef_!r}, intercept_={self.intercept_!r})"
        )
