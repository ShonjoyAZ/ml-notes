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


