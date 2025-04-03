"""Scalers, splitting, one-hot encoding and mean imputation."""

from __future__ import annotations

import math
import unittest

from mlnotes.preprocess import (
    MinMaxScaler,
    StandardScaler,
    impute_mean,
    one_hot,
    train_test_split,
)

GRID = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]


