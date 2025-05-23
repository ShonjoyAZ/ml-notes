"""Decision tree: impurity helpers, split search, limits and introspection."""

from __future__ import annotations

import math
import unittest

from mlnotes.tree import DecisionTreeClassifier, entropy, gini, information_gain

# outlook/wind -> play tennis. "overcast" is always a yes, so the tree only has
# to look at wind for the sunny and rainy branches.
PLAY_X = [
    ["sunny", "weak"],
    ["sunny", "strong"],
    ["sunny", "weak"],
    ["overcast", "weak"],
    ["overcast", "strong"],
    ["rain", "weak"],
    ["rain", "strong"],
    ["rain", "weak"],
    ["sunny", "strong"],
    ["overcast", "strong"],
]
PLAY_Y = ["yes", "no", "yes", "yes", "yes", "yes", "no", "yes", "no", "yes"]


class TestImpurity(unittest.TestCase):
    def test_gini_reference_values(self):
        self.assertEqual(gini([0, 0, 0, 0]), 0.0)
        self.assertAlmostEqual(gini([0, 0, 1, 1]), 0.5)
        self.assertAlmostEqual(gini([0, 1, 2]), 2 / 3)

    def test_entropy_reference_values(self):
        self.assertEqual(entropy([1, 1, 1]), 0.0)
        self.assertAlmostEqual(entropy([0, 0, 1, 1]), 1.0)
        self.assertAlmostEqual(entropy([0, 1, 1, 1]), -(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75)))

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            gini([])
        with self.assertRaises(ValueError):
            entropy([])

    def test_information_gain_perfect_split(self):
        gain = information_gain([0, 0, 1, 1], ["a", "a", "b", "b"], criterion="entropy")
        self.assertAlmostEqual(gain, 1.0)

    def test_information_gain_useless_split(self):
        self.assertAlmostEqual(information_gain([0, 1, 0, 1], ["a", "a", "a", "a"]), 0.0)

    def test_information_gain_validation(self):
        with self.assertRaises(ValueError):
            information_gain([0, 1], ["a"])
        with self.assertRaises(ValueError):
            information_gain([0, 1], ["a", "b"], criterion="mse")


