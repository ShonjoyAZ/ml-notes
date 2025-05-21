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


class DecisionTreeClassifier:
    """Multiway decision tree with a depth limit and a minimum leaf size.

    Parameters
    ----------
    max_depth:
        Maximum number of splits along any root-to-leaf path (``None`` = no
        limit).
    min_samples_split:
        A node is only considered for splitting when it holds at least this
        many samples.
    min_samples_leaf:
        Every child produced by a split must keep at least this many samples,
        which is the main guard against a tree that memorises single rows.
    criterion:
        ``"gini"`` (default) or ``"entropy"``.

    Attributes
    ----------
    tree_:
        The fitted root node.
    feature_importances_:
        Normalised impurity decrease attributed to each feature.
    n_features_in_:
        Width of the training matrix.
    classes_:
        Sorted list of labels seen during ``fit``.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "gini",
    ) -> None:
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be non-negative or None")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.tree_: _Node | None = None
        self.feature_importances_: list[float] = []
        self.n_features_in_: int = 0
        self.classes_: list = []
        self._raw_importances: list[float] = []

    # -- training --------------------------------------------------------
    def _majority(self, labels: Sequence):
        counts = _class_counts(labels)
        best_label, best_count = None, -1
        for label, count in counts.items():  # insertion order -> deterministic ties
            if count > best_count:
                best_label, best_count = label, count
        return best_label

    def _best_split(
        self,
        X: list[list],
        y: list,
    ) -> tuple[int | None, dict, float]:
        """Return ``(feature, groups, gain)`` for the best admissible split."""
        total = len(y)
        parent = _impurity(y, self.criterion)
        best_feature: int | None = None
        best_groups: dict = {}
        best_gain = 0.0
        for feature in range(self.n_features_in_):
            groups: dict = {}
            for row, label in zip(X, y):
                groups.setdefault(row[feature], []).append(label)
            if len(groups) < 2:
                continue
            if any(len(group) < self.min_samples_leaf for group in groups.values()):
                continue
            weighted = sum(
                len(group) / total * _impurity(group, self.criterion)
                for group in groups.values()
            )
            gain = parent - weighted
            if gain > best_gain + 1e-12:
                best_feature, best_groups, best_gain = feature, groups, gain
        return best_feature, best_groups, best_gain

    def _grow(self, X: list[list], y: list, depth: int) -> _Node:
        node = _Node(
            feature=None,
            children={},
            prediction=self._majority(y),
            counts=_class_counts(y),
            n_samples=len(y),
            impurity=_impurity(y, self.criterion),
        )
        if len(node.counts) == 1:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if len(y) < self.min_samples_split:
            return node

        feature, groups, gain = self._best_split(X, y)
        if feature is None:
            return node

        self._raw_importances[feature] += len(y) * gain
        node.feature = feature
        for value in groups:
            subset_X = [row for row in X if row[feature] == value]
            subset_y = [label for row, label in zip(X, y) if row[feature] == value]
            node.children[value] = self._grow(subset_X, subset_y, depth + 1)
        return node

    def fit(self, X: Sequence[Sequence], y: Sequence) -> "DecisionTreeClassifier":
        """Build the tree from a feature matrix and labels."""
        rows = [list(row) for row in X]
        labels = list(y)
        if not rows:
            raise ValueError("X must contain at least one row")
        if len(rows) != len(labels):
            raise ValueError("X and y must have the same number of rows")
        width = len(rows[0])
        if width == 0:
            raise ValueError("X rows must contain at least one feature")
        for index, row in enumerate(rows):
            if len(row) != width:
                raise ValueError(
                    f"ragged X: row 0 has {width} features, row {index} has {len(row)}"
                )
            for value in row:
                hash(value)  # unhashable values cannot be branches

        self.n_features_in_ = width
        self.classes_ = sorted(set(labels))
        self._raw_importances = [0.0] * width
        self.tree_ = self._grow(rows, labels, 0)

        total_importance = sum(self._raw_importances)
        if total_importance > 0:
            self.feature_importances_ = [value / total_importance for value in self._raw_importances]
        else:
            self.feature_importances_ = [0.0] * width
        return self

    # -- inference -------------------------------------------------------
    def _predict_one(self, row: Sequence) -> object:
        if self.tree_ is None:
            raise ValueError("model is not fitted yet, call fit() first")
        if len(row) != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features, got {len(row)}")
        node = self.tree_
        while not node.is_leaf:
            value = row[node.feature]
            child = node.children.get(value)
            if child is None:  # unseen category -> fall back to the majority label
                return node.prediction
            node = child
        return node.prediction

    def predict(self, X: Sequence[Sequence]) -> list:
        """Predict one label per row of ``X``."""
        return [self._predict_one(row) for row in X]

    def score(self, X: Sequence[Sequence], y: Sequence) -> float:
        """Mean accuracy over ``X``."""
        labels = list(y)
        predictions = self.predict(X)
        if len(labels) != len(predictions):
            raise ValueError("X and y must have the same number of rows")
        return sum(1 for t, p in zip(labels, predictions) if t == p) / len(labels)

    # -- introspection ---------------------------------------------------
    @property
    def depth(self) -> int:
        """Length of the longest root-to-leaf path (a stump has depth 0)."""
        if self.tree_ is None:
            raise ValueError("model is not fitted yet, call fit() first")

        def walk(node: _Node) -> int:
            if node.is_leaf:
                return 0
            return 1 + max(walk(child) for child in node.children.values())

        return walk(self.tree_)

    @property
    def n_leaves(self) -> int:
        """Number of leaf nodes in the fitted tree."""
        if self.tree_ is None:
            raise ValueError("model is not fitted yet, call fit() first")

        def walk(node: _Node) -> int:
            if node.is_leaf:
                return 1
            return sum(walk(child) for child in node.children.values())

        return walk(self.tree_)

    def export_text(self, feature_names: Sequence[str] | None = None) -> str:
        """Render the tree as indented text, one branch per line."""
        if self.tree_ is None:
            raise ValueError("model is not fitted yet, call fit() first")
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{i}" for i in range(self.n_features_in_)]
        )
        if len(names) != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} feature names, got {len(names)}"
            )
        lines: list[str] = []

        def walk(node: _Node, prefix: str) -> None:
            if node.is_leaf:
                lines.append(f"{prefix}=> predict {node.prediction!r} (n={node.n_samples})")
                return
            for value, child in node.children.items():
                lines.append(f"{prefix}{names[node.feature]} == {value!r}?")
                walk(child, prefix + "  ")

        walk(self.tree_, "")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "unfitted" if self.tree_ is None else f"depth={self.depth}, leaves={self.n_leaves}"
        return f"DecisionTreeClassifier(criterion={self.criterion!r}, {state})"
