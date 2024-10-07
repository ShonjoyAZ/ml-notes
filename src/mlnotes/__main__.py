"""Run ``python -m mlnotes`` for a one-screen tour of every estimator.

The numbers printed here come from tiny, fixed datasets so the output is
stable between runs; the unittest suite asserts the same values.
"""

from __future__ import annotations

from .cluster import KMeans
from .linear import LinearRegression
from .logistic import LogisticRegression
from .metrics import accuracy, confusion_matrix, f1, roc_auc
from .preprocess import StandardScaler, train_test_split
from .tree import DecisionTreeClassifier


def _section(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


