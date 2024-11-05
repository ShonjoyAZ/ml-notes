"""k-means clustering with k-means++ seeding, written with plain lists."""

from __future__ import annotations

import random
from typing import Sequence

__all__ = ["KMeans", "kmeans_plus_plus", "squared_distance", "elbow"]


def squared_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Squared Euclidean distance between two points."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _centroid(points: list[list[float]]) -> list[float]:
    width = len(points[0])
    return [sum(point[j] for point in points) / len(points) for j in range(width)]


