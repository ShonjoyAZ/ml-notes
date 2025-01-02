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


