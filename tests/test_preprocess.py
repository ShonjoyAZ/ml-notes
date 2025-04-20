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


class TestTrainTestSplit(unittest.TestCase):
    def setUp(self) -> None:
        self.X = [[float(i)] for i in range(10)]
        self.y = list(range(10))

    def test_split_sizes_for_fraction(self):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.3, random_state=0
        )
        self.assertEqual((len(X_train), len(X_test)), (7, 3))
        self.assertEqual((len(y_train), len(y_test)), (7, 3))

    def test_split_sizes_for_integer(self):
        X_train, X_test, _, _ = train_test_split(self.X, self.y, test_size=4, random_state=0)
        self.assertEqual((len(X_train), len(X_test)), (6, 4))

    def test_rows_stay_paired_with_their_labels(self):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=3, random_state=42
        )
        for rows, labels in ((X_train, y_train), (X_test, y_test)):
            for row, label in zip(rows, labels):
                self.assertEqual(int(row[0]), label)

    def test_split_is_a_partition(self):
        _, _, y_train, y_test = train_test_split(self.X, self.y, test_size=0.3, random_state=7)
        self.assertEqual(sorted(y_train + y_test), self.y)

    def test_seed_makes_split_reproducible(self):
        first = train_test_split(self.X, self.y, test_size=0.3, random_state=2024)
        second = train_test_split(self.X, self.y, test_size=0.3, random_state=2024)
        self.assertEqual(first, second)
        different = train_test_split(self.X, self.y, test_size=0.3, random_state=2025)
        self.assertNotEqual(first[3], different[3])

    def test_shuffle_false_keeps_order_and_takes_test_rows_first(self):
        # Same convention as scikit-learn: the test set is the leading slice.
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=3, shuffle=False
        )
        self.assertEqual(y_test, [0, 1, 2])
        self.assertEqual(y_train, [3, 4, 5, 6, 7, 8, 9])

    def test_returned_lists_are_independent_copies(self):
        X_train, X_test, _, _ = train_test_split(self.X, self.y, test_size=3, random_state=1)
        X_train[0][0] = 99.0
        self.assertNotIn(99.0, self.X[0])

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            train_test_split(self.X, self.y, test_size=1.0)
        with self.assertRaises(ValueError):
            train_test_split(self.X, self.y, test_size=10)
        with self.assertRaises(TypeError):
            train_test_split(self.X, self.y, test_size="half")
        with self.assertRaises(ValueError):
            train_test_split(self.X, self.y[:-1])


class TestOneHot(unittest.TestCase):
    def test_encodes_with_sorted_categories(self):
        rows, categories = one_hot(["b", "a", "b", "c"])
        self.assertEqual(categories, ["a", "b", "c"])
        self.assertEqual(rows, [[0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_explicit_categories_control_columns(self):
        rows, categories = one_hot([1, 2], categories=[2, 1, 3])
        self.assertEqual(categories, [2, 1, 3])
        self.assertEqual(rows, [[0, 1, 0], [1, 0, 0]])

    def test_unknown_value_raises(self):
        with self.assertRaises(ValueError):
            one_hot(["a"], categories=["b"])

    def test_empty_input_and_duplicate_categories_raise(self):
        with self.assertRaises(ValueError):
            one_hot([])
        with self.assertRaises(ValueError):
            one_hot(["a"], categories=["a", "a"])


class TestImputeMean(unittest.TestCase):
    def test_replaces_none_with_column_mean(self):
        filled = impute_mean([[1.0, None], [3.0, 4.0], [5.0, 8.0]])
        # Column 1 mean is (4 + 8) / 2 = 6.0; column 0 has no gaps.
        self.assertEqual(filled[0], [1.0, 6.0])
        self.assertEqual(filled[1], [3.0, 4.0])
        self.assertEqual(filled[2], [5.0, 8.0])

    def test_custom_sentinel(self):
        filled = impute_mean([[2.0, -999], [4.0, 10.0]], missing=-999)
        self.assertEqual(filled[0][1], 10.0)

    def test_all_missing_column_becomes_zero(self):
        filled = impute_mean([[None], [None]])
        self.assertEqual(filled, [[0.0], [0.0]])

    def test_ragged_input_raises(self):
        with self.assertRaises(ValueError):
            impute_mean([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            impute_mean([])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
