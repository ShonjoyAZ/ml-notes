"""k-means: seeding, convergence, inertia and the elbow helper."""

from __future__ import annotations

import random
import unittest

from mlnotes.cluster import KMeans, elbow, kmeans_plus_plus, squared_distance

# Three tight, well separated blobs in 2-D.
BLOBS = [
    [0.0, 0.0],
    [0.4, 0.2],
    [0.2, 0.5],
    [5.0, 5.0],
    [5.4, 4.8],
    [4.7, 5.2],
    [10.0, 0.0],
    [10.3, 0.4],
    [9.6, 0.6],
]


class TestDistances(unittest.TestCase):
    def test_squared_distance(self):
        self.assertEqual(squared_distance([0.0, 0.0], [3.0, 4.0]), 25.0)
        self.assertEqual(squared_distance([1.0, 1.0], [1.0, 1.0]), 0.0)

    def test_dimension_mismatch_raises(self):
        with self.assertRaises(ValueError):
            squared_distance([0.0], [1.0, 2.0])


