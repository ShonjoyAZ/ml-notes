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


def kmeans_plus_plus(
    X: Sequence[Sequence[float]],
    k: int,
    rng: random.Random | None = None,
) -> list[list[float]]:
    """Pick ``k`` initial centroids with the k-means++ rule.

    The first centre is sampled uniformly; every following centre is sampled
    with probability proportional to its squared distance from the closest
    centre chosen so far.  Passing a seeded ``random.Random`` makes the result
    reproducible.
    """
    points = [list(map(float, row)) for row in X]
    if not points:
        raise ValueError("X must contain at least one row")
    if not 1 <= k <= len(points):
        raise ValueError(f"k must be between 1 and {len(points)}, got {k}")
    generator = rng or random.Random(0)
    width = len(points[0])
    if any(len(point) != width for point in points):
        raise ValueError("X must not be ragged")

    centroids = [points[generator.randrange(len(points))][:]]
    while len(centroids) < k:
        distances = [
            min(squared_distance(point, centre) for centre in centroids)
            for point in points
        ]
        total = sum(distances)
        if total <= 0.0:
            # All points coincide with chosen centres: fill deterministically.
            for point in points:
                if point not in centroids:
                    centroids.append(point[:])
                    break
            else:
                centroids.append(points[0][:])
            continue
        threshold = generator.random() * total
        running = 0.0
        chosen = points[-1]
        for point, distance in zip(points, distances):
            running += distance
            if running >= threshold:
                chosen = point
                break
        centroids.append(chosen[:])
    return centroids


