"""Logistic regression: sigmoid, log loss, training and thresholding."""

from __future__ import annotations

import math
import unittest

from mlnotes.logistic import EPSILON, LogisticRegression, log_loss, sigmoid
from mlnotes.metrics import roc_auc
from mlnotes.preprocess import StandardScaler


class TestSigmoid(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertAlmostEqual(sigmoid(math.log(3)), 0.75, places=12)

    def test_saturation_does_not_overflow(self):
        self.assertLess(abs(sigmoid(-1000.0)), 1e-12)
        self.assertGreater(sigmoid(1000.0), 1 - 1e-12)

    def test_symmetry(self):
        for z in (-3.0, -0.5, 0.25, 2.0):
            self.assertAlmostEqual(sigmoid(z) + sigmoid(-z), 1.0, places=12)


class TestLogLoss(unittest.TestCase):
    def test_reference_value(self):
        self.assertAlmostEqual(log_loss([1, 0], [0.9, 0.2]), 0.16425203348601802, places=12)

    def test_confidence_is_rewarded(self):
        confident = log_loss([1, 0], [0.99, 0.01])
        unsure = log_loss([1, 0], [0.51, 0.49])
        self.assertLess(confident, unsure)

    def test_extreme_probabilities_are_clipped(self):
        # A confidently wrong positive prediction costs -log(EPSILON).
        self.assertAlmostEqual(log_loss([1, 1], [0.0, 0.0]), -math.log(EPSILON))
        # A perfectly confident pair is clipped to essentially zero loss.
        self.assertLess(log_loss([1, 0], [1.0, 0.0]), 1e-11)

    def test_length_validation(self):
        with self.assertRaises(ValueError):
            log_loss([1, 0], [0.5])
        with self.assertRaises(ValueError):
            log_loss([], [])


class TestLogisticRegression(unittest.TestCase):
    def setUp(self) -> None:
        self.X = [[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [5.0]]
        self.y = [0, 0, 0, 0, 1, 1, 1, 1]
        self.X_scaled = StandardScaler().fit_transform(self.X)

    def _model(self, **kwargs) -> LogisticRegression:
        defaults = {"learning_rate": 0.5, "n_iters": 2000}
        defaults.update(kwargs)
        return LogisticRegression(**defaults)

    def test_separable_data_is_classified_perfectly(self):
        model = self._model().fit(self.X_scaled, self.y)
        self.assertEqual(model.predict(self.X_scaled), self.y)
        self.assertEqual(model.score(self.X_scaled, self.y), 1.0)
        self.assertAlmostEqual(roc_auc(self.y, model.predict_proba(self.X_scaled)), 1.0)

    def test_probabilities_are_monotone_in_the_feature(self):
        model = self._model().fit(self.X_scaled, self.y)
        probabilities = model.predict_proba(self.X_scaled)
        self.assertEqual(probabilities, sorted(probabilities))
        self.assertTrue(all(0.0 < p < 1.0 for p in probabilities))

    def test_loss_decreases(self):
        model = self._model(n_iters=500).fit(self.X_scaled, self.y)
        self.assertAlmostEqual(model.loss_history_[0], math.log(2), places=12)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])
        self.assertEqual(model.n_iter_, 500)

    def test_decision_function_agrees_with_probabilities(self):
        model = self._model().fit(self.X_scaled, self.y)
        scores = model.decision_function(self.X_scaled)
        expected = [sigmoid(score) for score in scores]
        for actual, wanted in zip(model.predict_proba(self.X_scaled), expected):
            self.assertAlmostEqual(actual, wanted, places=12)

    def test_threshold_moves_the_decision_boundary(self):
        model = self._model().fit(self.X_scaled, self.y)
        # Fitted probabilities span 1e-06 to ~1.0, so the counts move with the
        # threshold: 5 positive at 0.01, 4 at 0.5, 3 at 0.99.
        self.assertEqual(sum(model.predict(self.X_scaled, threshold=0.01)), 5)
        self.assertEqual(sum(model.predict(self.X_scaled)), 4)
        self.assertEqual(sum(model.predict(self.X_scaled, threshold=0.99)), 3)

    def test_l2_penalty_shrinks_weights(self):
        plain = self._model().fit(self.X_scaled, self.y)
        regularised = self._model(l2=0.01).fit(self.X_scaled, self.y)
        self.assertLess(abs(regularised.coef_[0]), abs(plain.coef_[0]))

    def test_non_binary_labels_raise(self):
        with self.assertRaises(ValueError):
            self._model().fit([[0.0], [1.0]], [0, 2])

    def test_predict_before_fit_raises(self):
        with self.assertRaises(ValueError):
            self._model().predict_proba([[1.0]])

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            self._model().fit([[0.0], [1.0]], [0])
        with self.assertRaises(ValueError):
            LogisticRegression(threshold=1.5)
        with self.assertRaises(ValueError):
            LogisticRegression(l2=-1.0)
        model = self._model().fit(self.X, self.y)
        with self.assertRaises(ValueError):
            model.predict(self.X, threshold=2.0)
        with self.assertRaises(ValueError):
            model.predict([[1.0, 2.0]])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
