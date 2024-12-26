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


