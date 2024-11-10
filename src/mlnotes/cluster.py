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


class KMeans:
    """Lloyd's algorithm with k-means++ initialisation.

    Parameters
    ----------
    n_clusters:
        Number of clusters ``k``.
    max_iter:
        Iteration cap per initialisation.
    tol:
        Convergence threshold on the shift of the centroids (squared norm).
    n_init:
        Number of independent k-means++ runs; the lowest-inertia run wins.
    random_state:
        Seed for the private ``random.Random`` used by both initialisation and
        restarts, so results are reproducible.

    Attributes
    ----------
    centroids_:
        Final cluster centres.
    labels_:
        Cluster index per training row.
    inertia_:
        Sum of squared distances from each point to its assigned centre.
    n_iter_:
        Iterations used by the winning run.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-6,
        n_init: int = 10,
        random_state: int | None = 0,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if n_init < 1:
            raise ValueError("n_init must be at least 1")
        if tol < 0:
            raise ValueError("tol must not be negative")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.centroids_: list[list[float]] = []
        self.labels_: list[int] = []
        self.inertia_: float = 0.0
        self.n_iter_: int = 0

    # -- internals -------------------------------------------------------
    @staticmethod
    def _assign(points: list[list[float]], centroids: list[list[float]]) -> tuple[list[int], float]:
        labels: list[int] = []
        inertia = 0.0
        for point in points:
            best_index = 0
            best_distance = squared_distance(point, centroids[0])
            for index in range(1, len(centroids)):
                distance = squared_distance(point, centroids[index])
                if distance < best_distance:
                    best_index, best_distance = index, distance
            labels.append(best_index)
            inertia += best_distance
        return labels, inertia

    def _single_run(
        self,
        points: list[list[float]],
        rng: random.Random,
    ) -> tuple[list[list[float]], list[int], float, int]:
        centroids = kmeans_plus_plus(points, self.n_clusters, rng)
        labels: list[int] = []
        iterations = 0
        for step in range(self.max_iter):
            labels, inertia = self._assign(points, centroids)
            updated: list[list[float]] = []
            for index in range(self.n_clusters):
                members = [point for point, label in zip(points, labels) if label == index]
                if members:
                    updated.append(_centroid(members))
                else:
                    # Re-seed an empty cluster with the point that fits worst.
                    worst = max(
                        range(len(points)),
                        key=lambda i: squared_distance(points[i], centroids[labels[i]]),
                    )
                    updated.append(points[worst][:])
            shift = sum(
                squared_distance(old, new) for old, new in zip(centroids, updated)
            )
            centroids = updated
            iterations = step + 1
            if shift <= self.tol:
                break
        labels, inertia = self._assign(points, centroids)
        return centroids, labels, inertia, iterations

    # -- public API ------------------------------------------------------
    def fit(self, X: Sequence[Sequence[float]]) -> "KMeans":
        """Cluster ``X`` and store the best run's centroids and labels."""
        points = [list(map(float, row)) for row in X]
        if not points:
            raise ValueError("X must contain at least one row")
        width = len(points[0])
        if width == 0:
            raise ValueError("X rows must contain at least one feature")
        if any(len(point) != width for point in points):
            raise ValueError("X must not be ragged")
        if self.n_clusters > len(points):
            raise ValueError(
                f"n_clusters={self.n_clusters} exceeds the {len(points)} samples"
            )

        rng = random.Random(self.random_state)
        best: tuple[list[list[float]], list[int], float, int] | None = None
        for _ in range(self.n_init):
            candidate = self._single_run(points, rng)
            if best is None or candidate[2] < best[2] - 1e-12:
                best = candidate
        assert best is not None
        self.centroids_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        """Assign each row of ``X`` to its nearest centroid."""
        if not self.centroids_:
            raise ValueError("model is not fitted yet, call fit() first")
        points = [list(map(float, row)) for row in X]
        if not points:
            raise ValueError("X must contain at least one row")
        for point in points:
            if len(point) != len(self.centroids_[0]):
                raise ValueError(
                    f"expected {len(self.centroids_[0])} features, got {len(point)}"
                )
        labels, _ = self._assign(points, self.centroids_)
        return labels

    def fit_predict(self, X: Sequence[Sequence[float]]) -> list[int]:
        """Fit and return the training labels in one call."""
        return self.fit(X).labels_

    def score(self, X: Sequence[Sequence[float]]) -> float:
        """Negative inertia of ``X`` (higher is better, like scikit-learn)."""
        if not self.centroids_:
            raise ValueError("model is not fitted yet, call fit() first")
        _, inertia = self._assign([list(map(float, row)) for row in X], self.centroids_)
        return -inertia

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "unfitted" if not self.centroids_ else f"inertia={self.inertia_:.6f}"
        return f"KMeans(n_clusters={self.n_clusters}, {state})"


def elbow(
    X: Sequence[Sequence[float]],
    k_range: Sequence[int],
    **kwargs,
) -> list[tuple[int, float]]:
    """Fit one model per ``k`` in ``k_range`` and return ``(k, inertia)`` pairs.

    Extra keyword arguments are forwarded to :class:`KMeans`.  The result is
    ready to plot: the "elbow" is the ``k`` after which inertia stops dropping
    quickly.
    """
    ks = list(k_range)
    if not ks:
        raise ValueError("k_range must contain at least one value")
    if any(k < 1 for k in ks):
        raise ValueError("every k must be at least 1")
    results: list[tuple[int, float]] = []
    for k in ks:
        model = KMeans(n_clusters=k, **kwargs).fit(X)
        results.append((k, model.inertia_))
    return results
