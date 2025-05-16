"""A small ID3-style decision tree classifier using gini or entropy.

The tree performs **multiway** splits: every distinct value of the chosen
feature becomes one branch.  That mirrors textbook ID3 and is a good fit for
categorical data and small binned numeric columns.  See the notebook
``05_decision_tree`` for a walkthrough of the split search.
"""

from __future__ import annotations

import math
from typing import Sequence

__all__ = ["DecisionTreeClassifier", "gini", "entropy", "information_gain"]


def _class_counts(labels: Sequence) -> dict:
    counts: dict = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


def gini(labels: Sequence) -> float:
    """Gini impurity ``1 - sum(p_i^2)`` of a label vector.

    >>> gini([0, 0, 0, 0])
    0.0
    >>> round(gini([0, 0, 1, 1]), 4)
    0.5
    """
    if len(labels) == 0:
        raise ValueError("gini needs at least one label")
    total = len(labels)
    return 1.0 - sum((count / total) ** 2 for count in _class_counts(labels).values())


def entropy(labels: Sequence) -> float:
    """Shannon entropy in bits of a label vector."""
    if len(labels) == 0:
        raise ValueError("entropy needs at least one label")
    total = len(labels)
    result = 0.0
    for count in _class_counts(labels).values():
        probability = count / total
        result -= probability * math.log2(probability)
    return result


def _impurity(labels: Sequence, criterion: str) -> float:
    return gini(labels) if criterion == "gini" else entropy(labels)


def information_gain(
    labels: Sequence,
    values: Sequence,
    criterion: str = "gini",
) -> float:
    """Impurity drop obtained by splitting ``labels`` on ``values``.

    Raises ``ValueError`` for mismatched lengths or an unknown criterion.
    """
    if criterion not in ("gini", "entropy"):
        raise ValueError("criterion must be 'gini' or 'entropy'")
    label_list = list(labels)
    value_list = list(values)
    if len(label_list) != len(value_list):
        raise ValueError("labels and values must have the same length")
    if not label_list:
        raise ValueError("information_gain needs at least one sample")
    total = len(label_list)
    parent = _impurity(label_list, criterion)
    groups: dict = {}
    for value, label in zip(value_list, label_list):
        groups.setdefault(value, []).append(label)
    weighted = sum(
        len(group) / total * _impurity(group, criterion) for group in groups.values()
    )
    return parent - weighted


class _Node:
    """One node of the fitted tree."""

    __slots__ = ("feature", "children", "prediction", "counts", "n_samples", "impurity")

    def __init__(
        self,
        feature: int | None,
        children: dict,
        prediction,
        counts: dict,
        n_samples: int,
        impurity: float,
    ) -> None:
        self.feature = feature
        self.children = children
        self.prediction = prediction
        self.counts = counts
        self.n_samples = n_samples
        self.impurity = impurity

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


