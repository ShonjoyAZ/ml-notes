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


class TestKMeansPlusPlus(unittest.TestCase):
    def test_returns_k_distinct_points_from_the_data(self):
        centroids = kmeans_plus_plus(BLOBS, 3, random.Random(11))
        self.assertEqual(len(centroids), 3)
        self.assertEqual(len({tuple(point) for point in centroids}), 3)
        for centroid in centroids:
            self.assertIn(centroid, BLOBS)

    def test_seed_makes_initialisation_reproducible(self):
        first = kmeans_plus_plus(BLOBS, 3, random.Random(4))
        second = kmeans_plus_plus(BLOBS, 3, random.Random(4))
        self.assertEqual(first, second)

    def test_invalid_k_raises(self):
        with self.assertRaises(ValueError):
            kmeans_plus_plus(BLOBS, 0)
        with self.assertRaises(ValueError):
            kmeans_plus_plus(BLOBS, 10)
        with self.assertRaises(ValueError):
            kmeans_plus_plus([], 1)


class TestKMeans(unittest.TestCase):
    def test_separates_three_blobs(self):
        model = KMeans(n_clusters=3, random_state=7).fit(BLOBS)
        self.assertEqual(len(model.labels_), len(BLOBS))
        self.assertEqual(len({tuple(c) for c in model.centroids_}), 3)
        # Each blob must land in one cluster of its own.
        blob_labels = [model.labels_[i * 3 : i * 3 + 3] for i in range(3)]
        for labels in blob_labels:
            self.assertEqual(len(set(labels)), 1)
        self.assertEqual(len({labels[0] for labels in blob_labels}), 3)

    def test_inertia_matches_reference_value(self):
        model = KMeans(n_clusters=3, random_state=7).fit(BLOBS)
        self.assertAlmostEqual(model.inertia_, 29 / 30, places=9)
        manual = sum(
            squared_distance(point, model.centroids_[label])
            for point, label in zip(BLOBS, model.labels_)
        )
        self.assertAlmostEqual(manual, model.inertia_, places=12)

    def test_single_cluster_inertia_is_total_variance(self):
        model = KMeans(n_clusters=1).fit([[0.0], [2.0], [4.0]])
        self.assertEqual(model.labels_, [0, 0, 0])
        self.assertAlmostEqual(model.inertia_, 8.0)
        self.assertAlmostEqual(model.centroids_[0][0], 2.0)

    def test_predict_assigns_new_points_to_the_nearest_centroid(self):
        model = KMeans(n_clusters=3, random_state=7).fit(BLOBS)
        labels = model.predict([[0.1, 0.1], [5.1, 5.1], [10.1, 0.2]])
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual(labels, model.predict([[0.1, 0.1], [5.1, 5.1], [10.1, 0.2]]))

    def test_fit_predict_and_score(self):
        model = KMeans(n_clusters=3, random_state=1)
        labels = model.fit_predict(BLOBS)
        self.assertEqual(labels, model.labels_)
        self.assertAlmostEqual(model.score(BLOBS), -model.inertia_)

    def test_duplicate_points_do_not_produce_empty_centroids(self):
        model = KMeans(n_clusters=2, random_state=0).fit([[1.0], [1.0], [9.0], [9.0]])
        self.assertEqual(len(model.centroids_), 2)
        self.assertAlmostEqual(model.inertia_, 0.0)

    def test_elbow_returns_decreasing_inertia(self):
        results = elbow(BLOBS, range(1, 5), random_state=7, n_init=3)
        self.assertEqual([k for k, _ in results], [1, 2, 3, 4])
        inertias = [inertia for _, inertia in results]
        self.assertEqual(inertias, sorted(inertias, reverse=True))
        self.assertAlmostEqual(inertias[2], 29 / 30, places=9)
        self.assertGreater(inertias[3], 0.0)

    def test_elbow_validation(self):
        with self.assertRaises(ValueError):
            elbow(BLOBS, [])
        with self.assertRaises(ValueError):
            elbow(BLOBS, [0])

    def test_model_reproducible_across_runs(self):
        first = KMeans(n_clusters=3, random_state=3).fit(BLOBS)
        second = KMeans(n_clusters=3, random_state=3).fit(BLOBS)
        self.assertEqual(first.labels_, second.labels_)
        self.assertEqual(first.centroids_, second.centroids_)

    def test_invalid_configuration_raises(self):
        with self.assertRaises(ValueError):
            KMeans(n_clusters=0)
        with self.assertRaises(ValueError):
            KMeans(max_iter=0)
        with self.assertRaises(ValueError):
            KMeans(n_init=0)
        with self.assertRaises(ValueError):
            KMeans(tol=-1.0)
        with self.assertRaises(ValueError):
            KMeans(n_clusters=10).fit(BLOBS)
        with self.assertRaises(ValueError):
            KMeans(n_clusters=2).fit([])
        with self.assertRaises(ValueError):
            KMeans(n_clusters=2).fit([[1.0, 2.0], [3.0]])

    def test_predict_before_fit_raises(self):
        with self.assertRaises(ValueError):
            KMeans().predict([[0.0]])

    def test_predict_feature_mismatch_raises(self):
        model = KMeans(n_clusters=2, random_state=0).fit(BLOBS)
        with self.assertRaises(ValueError):
            model.predict([[1.0, 2.0, 3.0]])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
