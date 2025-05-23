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


