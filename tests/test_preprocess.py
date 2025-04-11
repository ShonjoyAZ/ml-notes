"""Scalers, splitting, one-hot encoding and mean imputation."""

from __future__ import annotations

import math
import unittest

from mlnotes.preprocess import (
    MinMaxScaler,
    StandardScaler,
    impute_mean,
    one_hot,
    train_test_split,
)

GRID = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]


class TestStandardScaler(unittest.TestCase):
    def test_learned_statistics(self):
        scaler = StandardScaler().fit(GRID)
        self.assertEqual(scaler.mean_, [3.0, 4.0])
        deviation = math.sqrt(8 / 3)
        self.assertAlmostEqual(scaler.scale_[0], deviation, places=12)
        self.assertAlmostEqual(scaler.scale_[1], deviation, places=12)

    def test_transform_centres_and_scales(self):
        scaler = StandardScaler()
        scaled = scaler.fit_transform(GRID)
        self.assertAlmostEqual(scaled[0][0], -2 / math.sqrt(8 / 3), places=12)
        self.assertAlmostEqual(scaled[2][1], 2 / math.sqrt(8 / 3), places=12)
        column_means = [sum(row[j] for row in scaled) / len(scaled) for j in range(2)]
        for mean in column_means:
            self.assertAlmostEqual(mean, 0.0, places=12)

    def test_inverse_transform_round_trip(self):
        scaler = StandardScaler().fit(GRID)
        restored = scaler.inverse_transform(scaler.transform(GRID))
        for original_row, restored_row in zip(GRID, restored):
            for original, back in zip(original_row, restored_row):
                self.assertAlmostEqual(original, back, places=12)

    def test_constant_feature_is_zeroed_not_divided_by_zero(self):
        scaler = StandardScaler().fit([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        self.assertEqual(scaler.scale_[1], 1.0)
        scaled = scaler.transform([[1.0, 5.0]])
        self.assertAlmostEqual(scaled[0][1], 0.0)

    def test_unfitted_scaler_raises(self):
        with self.assertRaises(ValueError):
            StandardScaler().transform(GRID)
        with self.assertRaises(ValueError):
            StandardScaler().inverse_transform(GRID)

    def test_feature_count_mismatch_raises(self):
        scaler = StandardScaler().fit(GRID)
        with self.assertRaises(ValueError):
            scaler.transform([[1.0]])


class TestMinMaxScaler(unittest.TestCase):
    def test_default_range_is_zero_to_one(self):
        scaled = MinMaxScaler().fit_transform(GRID)
        self.assertEqual(scaled[0], [0.0, 0.0])
        self.assertEqual(scaled[2], [1.0, 1.0])
        self.assertAlmostEqual(scaled[1][0], 0.5)

    def test_custom_range(self):
        scaled = MinMaxScaler(feature_range=(-1.0, 1.0)).fit_transform(GRID)
        self.assertEqual(scaled[0], [-1.0, -1.0])
        self.assertEqual(scaled[2], [1.0, 1.0])
        self.assertAlmostEqual(scaled[1][1], 0.0)

    def test_constant_feature_maps_to_range_low(self):
        scaled = MinMaxScaler().fit_transform([[1.0, 7.0], [9.0, 7.0]])
        self.assertEqual(scaled[0][1], 0.0)
        self.assertEqual(scaled[1][1], 0.0)

    def test_inverse_transform_round_trip(self):
        scaler = MinMaxScaler(feature_range=(0.0, 10.0)).fit(GRID)
        restored = scaler.inverse_transform(scaler.transform(GRID))
        for original_row, restored_row in zip(GRID, restored):
            for original, back in zip(original_row, restored_row):
                self.assertAlmostEqual(original, back, places=12)

    def test_invalid_range_raises(self):
        with self.assertRaises(ValueError):
            MinMaxScaler(feature_range=(1.0, 1.0))

    def test_unfitted_scaler_raises(self):
        with self.assertRaises(ValueError):
            MinMaxScaler().transform(GRID)


