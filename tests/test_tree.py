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


class TestDecisionTreeClassifier(unittest.TestCase):
    def test_learns_the_training_data(self):
        tree = DecisionTreeClassifier(max_depth=3, criterion="entropy").fit(PLAY_X, PLAY_Y)
        self.assertEqual(tree.score(PLAY_X, PLAY_Y), 1.0)
        self.assertEqual(tree.depth, 2)
        self.assertEqual(tree.n_leaves, 4)
        self.assertEqual(tree.n_features_in_, 2)
        self.assertEqual(tree.classes_, ["no", "yes"])

    def test_gini_and_entropy_both_fit(self):
        for criterion in ("gini", "entropy"):
            tree = DecisionTreeClassifier(criterion=criterion).fit(PLAY_X, PLAY_Y)
            self.assertEqual(tree.score(PLAY_X, PLAY_Y), 1.0)

    def test_feature_importances_are_normalised(self):
        tree = DecisionTreeClassifier(criterion="entropy").fit(PLAY_X, PLAY_Y)
        self.assertAlmostEqual(sum(tree.feature_importances_), 1.0, places=12)
        self.assertGreater(tree.feature_importances_[1], 0.0)

    def test_max_depth_zero_predicts_the_majority_label(self):
        tree = DecisionTreeClassifier(max_depth=0).fit(PLAY_X, PLAY_Y)
        self.assertEqual(tree.depth, 0)
        self.assertEqual(tree.predict([["sunny", "weak"]]), ["yes"])
        self.assertAlmostEqual(tree.score(PLAY_X, PLAY_Y), PLAY_Y.count("yes") / len(PLAY_Y))

    def test_min_samples_leaf_limits_splitting(self):
        tree = DecisionTreeClassifier(min_samples_leaf=4).fit(PLAY_X, PLAY_Y)
        self.assertEqual(tree.n_leaves, 2)
        self.assertEqual(tree.depth, 1)

    def test_unseen_category_falls_back_to_node_majority(self):
        tree = DecisionTreeClassifier(criterion="entropy").fit(PLAY_X, PLAY_Y)
        # "foggy" never appears; the root majority label is used.
        self.assertEqual(tree.predict([["foggy", "weak"]]), ["yes"])

    def test_predictions_are_per_row(self):
        tree = DecisionTreeClassifier(criterion="entropy").fit(PLAY_X, PLAY_Y)
        predictions = tree.predict([["overcast", "strong"], ["rain", "strong"]])
        self.assertEqual(predictions, ["yes", "no"])

    def test_export_text_mentions_features_and_predictions(self):
        tree = DecisionTreeClassifier(criterion="entropy").fit(PLAY_X, PLAY_Y)
        text = tree.export_text(["outlook", "wind"])
        self.assertIn("wind ==", text)
        self.assertIn("=> predict", text)
        with self.assertRaises(ValueError):
            tree.export_text(["only_one_name"])

    def test_unfitted_tree_raises(self):
        tree = DecisionTreeClassifier()
        with self.assertRaises(ValueError):
            tree.predict([[1]])
        with self.assertRaises(ValueError):
            tree.depth

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            DecisionTreeClassifier().fit([], [])
        with self.assertRaises(ValueError):
            DecisionTreeClassifier().fit([[1], [2]], [1])
        with self.assertRaises(ValueError):
            DecisionTreeClassifier().fit([[1, 2], [3]], [1, 2])
        with self.assertRaises(ValueError):
            DecisionTreeClassifier(max_depth=-1)
        with self.assertRaises(ValueError):
            DecisionTreeClassifier(min_samples_split=1)
        with self.assertRaises(ValueError):
            DecisionTreeClassifier(min_samples_leaf=0)
        with self.assertRaises(ValueError):
            DecisionTreeClassifier(criterion="mse")

    def test_feature_count_mismatch_at_predict_time(self):
        tree = DecisionTreeClassifier().fit(PLAY_X, PLAY_Y)
        with self.assertRaises(ValueError):
            tree.predict([["sunny"]])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
