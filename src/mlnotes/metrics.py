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


def _binary_counts(
    y_true: Sequence,
    y_pred: Sequence,
    positive,
    labels: Sequence | None,
) -> tuple[int, int, int, int]:
    """Return ``(tp, fp, fn, tn)`` for a binary problem.

    ``positive`` must actually occur in the data, or be declared through
    ``labels=[positive, other]``; otherwise the metric would silently mean
    nothing -- a typo in ``positive=`` should never pass unnoticed.
    """
    if labels is not None and len(labels) != 2:
        raise ValueError("labels must hold exactly two entries for a binary metric")
    observed = set(y_true) | set(y_pred)
    if positive not in observed and (labels is None or positive not in labels):
        raise ValueError(
            f"positive label {positive!r} never appears in y_true/y_pred; "
            "pass labels=[..., ...] to declare the two classes explicitly"
        )
    others = observed - {positive}
    if len(others) > 1:
        raise ValueError(
            "binary metrics need at most two distinct labels, "
            f"found {sorted(observed)!r}"
        )
    tp = fp = fn = 0
    for truth, pred in zip(y_true, y_pred):
        if pred == positive:
            if truth == positive:
                tp += 1
            else:
                fp += 1
        elif truth == positive:
            fn += 1
    tn = len(y_true) - tp - fp - fn
    return tp, fp, fn, tn


def precision(
    y_true: Sequence,
    y_pred: Sequence,
    positive=1,
    labels: Sequence | None = None,
    zero_division: float = 0.0,
) -> float:
    """``tp / (tp + fp)``: how often a positive prediction is correct."""
    tp, fp, _, _ = _binary_counts(y_true, y_pred, positive, labels)
    return tp / (tp + fp) if tp + fp else zero_division


def recall(
    y_true: Sequence,
    y_pred: Sequence,
    positive=1,
    labels: Sequence | None = None,
    zero_division: float = 0.0,
) -> float:
    """``tp / (tp + fn)``: how much of the positive class was found."""
    tp, _, fn, _ = _binary_counts(y_true, y_pred, positive, labels)
    return tp / (tp + fn) if tp + fn else zero_division


def f1(
    y_true: Sequence,
    y_pred: Sequence,
    positive=1,
    labels: Sequence | None = None,
    zero_division: float = 0.0,
) -> float:
    """Harmonic mean of precision and recall (0.0 when both are zero)."""
    p = precision(y_true, y_pred, positive, labels, zero_division)
    r = recall(y_true, y_pred, positive, labels, zero_division)
    return 2 * p * r / (p + r) if p + r else zero_division


def roc_auc(y_true: Sequence, y_score: Sequence[float]) -> float:
    """Area under the ROC curve via the rank (Mann-Whitney U) formulation.

    ``y_true`` must contain exactly two distinct labels; the larger of the two
    (e.g. ``1`` versus ``0``, or ``True`` versus ``False``) is treated as the
    positive class.  Tied scores receive their average rank, which yields the
    trapezoidal ROC area without materialising the curve.
    """
    _check_paired(y_true, y_score)
    classes = sorted(set(y_true))
    if len(classes) != 2:
        raise ValueError(f"roc_auc needs exactly two classes, found {len(classes)}")
    negative, positive = classes[0], classes[1]

    ranked = sorted(
        ((float(score), label) for score, label in zip(y_score, y_true)),
        key=lambda pair: pair[0],
    )
    # Average ranks for ties so the statistic stays unbiased.
    ranks = [0.0] * len(ranked)
    position = 0
    while position < len(ranked):
        end = position
        while end + 1 < len(ranked) and ranked[end + 1][0] == ranked[position][0]:
            end += 1
        average_rank = (position + end) / 2 + 1
        for index in range(position, end + 1):
            ranks[index] = average_rank
        position = end + 1

    positives = sum(1 for label in y_true if label == positive)
    negatives = len(y_true) - positives
    rank_sum = sum(
        rank for rank, (_, label) in zip(ranks, ranked) if label == positive
    )
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def mse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean squared error."""
    _check_paired(y_true, y_pred)
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root mean squared error, in the units of the target."""
    return mse(y_true, y_pred) ** 0.5


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean absolute error."""
    _check_paired(y_true, y_pred)
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)


def r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Coefficient of determination ``1 - SS_res / SS_tot``.

    Returns ``1.0`` for a perfect fit.  If the target is constant, ``SS_tot``
    is zero and the value is ``1.0`` when the fit is exact, else ``0.0``.
    """
    _check_paired(y_true, y_pred)
    mean = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean) ** 2 for t in y_true)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1 - ss_res / ss_tot


#: Familiar alias used by scikit-learn; identical call signature.
r2_score = r2
