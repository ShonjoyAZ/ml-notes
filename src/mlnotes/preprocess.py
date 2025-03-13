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


