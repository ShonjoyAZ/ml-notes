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


