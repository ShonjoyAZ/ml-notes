"""Binary logistic regression trained with batch gradient descent."""

from __future__ import annotations

import math
from typing import Sequence

from .linear import as_matrix, as_vector

__all__ = ["LogisticRegression", "sigmoid", "log_loss", "EPSILON"]

#: Probabilities are clipped to this distance from 0 and 1 before taking logs so
#: ``log(0)`` never reaches the loss computation.
EPSILON = 1e-12


