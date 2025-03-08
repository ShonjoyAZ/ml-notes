"""Metric behaviour, including hand-computed reference values."""

from __future__ import annotations

import unittest

from mlnotes.metrics import (
    accuracy,
    confusion_matrix,
    f1,
    mae,
    mse,
    precision,
    r2,
    r2_score,
    recall,
    rmse,
    roc_auc,
)


class TestClassificationMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.y_true = [1, 0, 1, 1, 0, 1, 0, 0]
        self.y_pred = [1, 0, 1, 0, 0, 1, 1, 0]

    def test_accuracy_matches_hand_count(self):
        self.assertAlmostEqual(accuracy(self.y_true, self.y_pred), 0.75)

    def test_accuracy_perfect_and_reversed(self):
        self.assertEqual(accuracy([1, 1, 0], [1, 1, 0]), 1.0)
        self.assertEqual(accuracy([1, 1, 0], [0, 0, 1]), 0.0)

    def test_confusion_matrix_uses_tp_fp_fn_tn_layout(self):
        matrix = confusion_matrix(self.y_true, self.y_pred)
        self.assertEqual(matrix, [[3, 1], [1, 3]])

    def test_confusion_matrix_respects_explicit_labels(self):
        matrix = confusion_matrix(self.y_true, self.y_pred, labels=[1, 0])
        self.assertEqual(matrix, [[3, 1], [1, 3]])
        # Rows are actual labels, columns predicted: one "a" predicted as "b".
        three_way = confusion_matrix(["b", "a", "c"], ["b", "b", "c"], labels=["a", "b", "c"])
        self.assertEqual(three_way, [[0, 1, 0], [0, 1, 0], [0, 0, 1]])

    def test_precision_recall_f1_reference_values(self):
        self.assertAlmostEqual(precision(self.y_true, self.y_pred), 0.75)
        self.assertAlmostEqual(recall(self.y_true, self.y_pred), 0.75)
        self.assertAlmostEqual(f1(self.y_true, self.y_pred), 0.75)

    def test_zero_division_policy(self):
        # Declaring both classes keeps the "no positive predictions" case usable.
        self.assertEqual(precision([0, 0], [0, 0], labels=[1, 0]), 0.0)
        self.assertEqual(recall([0, 0], [0, 0], labels=[1, 0]), 0.0)
        self.assertEqual(f1([0, 0], [0, 0], labels=[1, 0]), 0.0)
        self.assertEqual(precision([0, 0], [0, 0], labels=[1, 0], zero_division=1.0), 1.0)

    def test_undeclared_positive_label_raises(self):
        with self.assertRaises(ValueError):
            precision([0, 0], [0, 0])

    def test_non_default_positive_label(self):
        # Positive class is "spam"; two of three positives found, no false alarms.
        y_true = ["spam", "spam", "ham", "spam"]
        y_pred = ["spam", "spam", "ham", "ham"]
        self.assertAlmostEqual(precision(y_true, y_pred, positive="spam"), 1.0)
        self.assertAlmostEqual(recall(y_true, y_pred, positive="spam"), 2 / 3)
        self.assertAlmostEqual(f1(y_true, y_pred, positive="spam"), 0.8)

    def test_roc_auc_perfect_ranking(self):
        self.assertEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)

    def test_roc_auc_known_imperfect_ranking(self):
        # One negative outranks one positive, so U = 3 of 4 pairs.
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)

    def test_roc_auc_all_ties_is_one_half(self):
        self.assertAlmostEqual(roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_roc_auc_requires_two_classes(self):
        with self.assertRaises(ValueError):
            roc_auc([1, 1, 1], [0.2, 0.5, 0.9])

    def test_classification_metric_input_validation(self):
        with self.assertRaises(ValueError):
            accuracy([1, 0], [1])
        with self.assertRaises(ValueError):
            accuracy([], [])
        with self.assertRaises(ValueError):
            precision([1, 0, 1], [1, 0, 0], positive=5)
        with self.assertRaises(ValueError):
            confusion_matrix([1, 0], [1, 0], labels=[1, 1])


class TestRegressionMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.y_true = [3.0, -0.5, 2.0, 7.0]
        self.y_pred = [2.5, 0.0, 2.0, 8.0]

    def test_mse_rmse_mae(self):
        self.assertAlmostEqual(mse(self.y_true, self.y_pred), 0.375)
        self.assertAlmostEqual(rmse(self.y_true, self.y_pred), 0.6123724356957945)
        self.assertAlmostEqual(mae(self.y_true, self.y_pred), 0.5)

    def test_r2_reference_value(self):
        self.assertAlmostEqual(r2(self.y_true, self.y_pred), 0.9486081370449679)
        self.assertIs(r2_score, r2)

    def test_r2_perfect_fit_is_one(self):
        self.assertEqual(r2([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)

    def test_r2_constant_target(self):
        self.assertEqual(r2([4.0, 4.0], [4.0, 4.0]), 1.0)
        self.assertEqual(r2([4.0, 4.0], [4.0, 5.0]), 0.0)

    def test_regression_input_validation(self):
        with self.assertRaises(ValueError):
            mse([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            mae([], [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
