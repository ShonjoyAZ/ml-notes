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


class StandardScaler:
    """Centre to zero mean and scale to unit variance.

    Uses the population standard deviation (``ddof=0``), matching the usual
    "z-score everything" recipe.  Constant features are left unscaled with a
    divisor of ``1.0`` so they become all zeros instead of raising.
    """

    def __init__(self) -> None:
        self.mean_: list[float] = []
        self.scale_: list[float] = []

    def fit(self, X: Sequence[Sequence[float]]) -> "StandardScaler":
        """Learn the per-feature mean and standard deviation."""
        rows = as_matrix(X)
        columns = _columns(rows)
        self.mean_ = [sum(column) / len(column) for column in columns]
        self.scale_ = []
        for column, mean in zip(columns, self.mean_):
            variance = sum((value - mean) ** 2 for value in column) / len(column)
            deviation = math.sqrt(variance)
            self.scale_.append(deviation if deviation > 0 else 1.0)
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Apply the learned scaling."""
        if not self.mean_:
            raise ValueError("scaler is not fitted yet, call fit() first")
        rows = as_matrix(X)
        if _column_count(rows) != len(self.mean_):
            raise ValueError(
                f"expected {len(self.mean_)} features, got {_column_count(rows)}"
            )
        return [
            [(value - mean) / scale for value, mean, scale in zip(row, self.mean_, self.scale_)]
            for row in rows
        ]

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Fit on ``X`` and return the transformed copy."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Map scaled rows back to the original units."""
        if not self.mean_:
            raise ValueError("scaler is not fitted yet, call fit() first")
        rows = as_matrix(X)
        if _column_count(rows) != len(self.mean_):
            raise ValueError(
                f"expected {len(self.mean_)} features, got {_column_count(rows)}"
            )
        return [
            [value * scale + mean for value, mean, scale in zip(row, self.mean_, self.scale_)]
            for row in rows
        ]


class MinMaxScaler:
    """Scale every feature into ``[feature_range[0], feature_range[1]]``."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        low, high = feature_range
        if high <= low:
            raise ValueError("feature_range must be (low, high) with high > low")
        self.feature_range = (float(low), float(high))
        self.data_min_: list[float] = []
        self.data_max_: list[float] = []

    def fit(self, X: Sequence[Sequence[float]]) -> "MinMaxScaler":
        """Learn the per-feature minimum and maximum."""
        rows = as_matrix(X)
        columns = _columns(rows)
        self.data_min_ = [min(column) for column in columns]
        self.data_max_ = [max(column) for column in columns]
        return self

    def _span(self) -> list[float]:
        low, high = self.feature_range
        return [
            (high - low) / (largest - smallest) if largest > smallest else 1.0
            for smallest, largest in zip(self.data_min_, self.data_max_)
        ]

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Apply the learned min/max mapping."""
        if not self.data_min_:
            raise ValueError("scaler is not fitted yet, call fit() first")
        rows = as_matrix(X)
        if _column_count(rows) != len(self.data_min_):
            raise ValueError(
                f"expected {len(self.data_min_)} features, got {_column_count(rows)}"
            )
        low = self.feature_range[0]
        spans = self._span()
        result = []
        for row in rows:
            scaled = []
            for value, smallest, largest, span in zip(
                row, self.data_min_, self.data_max_, spans
            ):
                if largest == smallest:
                    scaled.append(low)
                else:
                    scaled.append(low + (value - smallest) * span)
            result.append(scaled)
        return result

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Fit on ``X`` and return the transformed copy."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        """Map scaled rows back to the original units."""
        if not self.data_min_:
            raise ValueError("scaler is not fitted yet, call fit() first")
        rows = as_matrix(X)
        if _column_count(rows) != len(self.data_min_):
            raise ValueError(
                f"expected {len(self.data_min_)} features, got {_column_count(rows)}"
            )
        low = self.feature_range[0]
        spans = self._span()
        return [
            [
                smallest + (value - low) / span
                for value, smallest, span in zip(row, self.data_min_, spans)
            ]
            for row in rows
        ]


def _resolve_test_size(test_size: float | int, n_samples: int) -> int:
    if isinstance(test_size, float):
        if not 0.0 < test_size < 1.0:
            raise ValueError("float test_size must lie strictly between 0 and 1")
        count = math.ceil(test_size * n_samples)
    elif isinstance(test_size, int):
        count = test_size
    else:
        raise TypeError("test_size must be a float fraction or an int count")
    if count <= 0 or count >= n_samples:
        raise ValueError(
            f"test_size {test_size!r} leaves nothing for train or test "
            f"with {n_samples} samples"
        )
    return count


def train_test_split(
    X: Sequence[Sequence],
    y: Sequence,
    test_size: float | int = 0.25,
    random_state: int | None = None,
    shuffle: bool = True,
) -> tuple[list, list, list, list]:
    """Split ``X`` and ``y`` into train/test parts.

    Returns ``(X_train, X_test, y_train, y_test)`` as fresh lists, so mutating
    one side never leaks into the other.  ``random_state`` seeds a private
    ``random.Random`` instance, which keeps results reproducible without
    touching the global RNG.

    Test rows are taken from the front of the shuffled index list, matching
    scikit-learn's convention: with ``shuffle=False`` the last rows are the
    training rows and the first ``test_size`` rows are the test set.
    """
    rows = [list(row) for row in X]
    targets = list(y)
    if len(rows) != len(targets):
        raise ValueError(
            f"length mismatch: X has {len(rows)} rows, y has {len(targets)} values"
        )
    if not rows:
        raise ValueError("cannot split an empty dataset")
    n_samples = len(rows)
    count = _resolve_test_size(test_size, n_samples)

    indices = list(range(n_samples))
    if shuffle:
        random.Random(random_state).shuffle(indices)
    test_indices = indices[:count]
    train_indices = indices[count:]

    X_train = [rows[i] for i in train_indices]
    X_test = [rows[i] for i in test_indices]
    y_train = [targets[i] for i in train_indices]
    y_test = [targets[i] for i in test_indices]
    return X_train, X_test, y_train, y_test


def one_hot(
    values: Sequence,
    categories: Sequence | None = None,
) -> tuple[list[list[int]], list]:
    """One-hot encode a single column of categories.

    Returns ``(encoded_rows, categories)``.  When ``categories`` is omitted the
    sorted set of observed values is used, and the returned list tells you the
    column order.  Unseen values raise ``ValueError`` instead of silently
    producing an all-zero row that would hide a data bug.
    """
    raw = list(values)
    if not raw:
        raise ValueError("values must contain at least one entry")
    order = list(categories) if categories is not None else sorted(set(raw))
    if not order:
        raise ValueError("categories must not be empty")
    if len(set(order)) != len(order):
        raise ValueError("categories must not contain duplicates")
    index = {category: position for position, category in enumerate(order)}
    encoded: list[list[int]] = []
    for value in raw:
        if value not in index:
            raise ValueError(f"value {value!r} is not in categories {order!r}")
        row = [0] * len(order)
        row[index[value]] = 1
        encoded.append(row)
    return encoded, order


def impute_mean(
    X: Sequence[Sequence[float | None]],
    missing: object = None,
) -> list[list[float]]:
    """Replace missing entries with the feature's mean.

    ``missing`` marks the sentinel (``None`` by default); anything that
    compares equal to it is treated as absent.  A column that is entirely
    missing is filled with ``0.0`` so downstream maths keeps working.
    """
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

    means: list[float] = []
    for j in range(width):
        present = [
            float(row[j])
            for row in rows
            if row[j] is not missing and row[j] != missing
        ]
        means.append(sum(present) / len(present) if present else 0.0)

    filled: list[list[float]] = []
    for row in rows:
        filled.append(
            [
                means[j] if (value is missing or value == missing) else float(value)
                for j, value in enumerate(row)
            ]
        )
    return filled
