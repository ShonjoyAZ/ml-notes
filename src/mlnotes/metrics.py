"""Evaluation metrics implemented with the Python standard library only.

Every function takes plain sequences (lists, tuples or generators are not
accepted -- convert once with ``list``) and returns a Python ``float`` or
``int``.  All functions validate their inputs so a shape mistake surfaces as a
clear ``ValueError`` instead of a silently wrong number.
"""

from __future__ import annotations

from typing import Sequence

__all__ = [
    "accuracy",
    "confusion_matrix",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "mse",
    "rmse",
    "mae",
    "r2",
    "r2_score",
]


def _check_paired(y_true: Sequence[float], y_pred: Sequence[float]) -> None:
    """Raise ``ValueError`` when the two sequences cannot be paired up."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"length mismatch: y_true has {len(y_true)} values, "
            f"y_pred has {len(y_pred)}"
        )
    if len(y_true) == 0:
        raise ValueError("cannot compute a metric over zero samples")


def _labels(y_true: Sequence, y_pred: Sequence, labels: Sequence | None) -> list:
    """Resolve the label order used by the confusion matrix."""
    resolved = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    if not resolved:
        raise ValueError("no labels to evaluate")
    if len(set(resolved)) != len(resolved):
        raise ValueError("labels must not contain duplicates")
    return resolved


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    """Fraction of predictions that exactly match the reference label.

    >>> accuracy([1, 0, 1, 1], [1, 0, 0, 1])
    0.75
    """
    _check_paired(y_true, y_pred)
    hits = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred)
    return hits / len(y_true)


def confusion_matrix(
    y_true: Sequence,
    y_pred: Sequence,
    labels: Sequence | None = None,
) -> list[list[int]]:
    """Return counts as ``matrix[actual][predicted]``.

    Row and column order follow ``labels`` when given, otherwise the sorted
    union of both sequences.  ``matrix[i][j]`` is the number of samples whose
    true label is ``labels[i]`` and predicted label is ``labels[j]``.
    """
    _check_paired(y_true, y_pred)
    order = _labels(y_true, y_pred, labels)
    index = {label: position for position, label in enumerate(order)}
    matrix = [[0 for _ in order] for _ in order]
    for truth, pred in zip(y_true, y_pred):
        try:
            row = index[truth]
        except KeyError as exc:  # pragma: no cover - defensive, labels may be partial
            raise ValueError(f"unexpected true label: {truth!r}") from exc
        try:
            col = index[pred]
        except KeyError as exc:  # pragma: no cover
            raise ValueError(f"unexpected predicted label: {pred!r}") from exc
        matrix[row][col] += 1
    return matrix


