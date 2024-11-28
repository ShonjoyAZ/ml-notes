"""Linear regression: normal equation, gradient descent and validation."""

from __future__ import annotations

import unittest

from mlnotes.linear import LinearRegression, solve_linear_system
from mlnotes.metrics import r2

EXACT_X = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
EXACT_Y = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]  # y = 2x + 1

NOISY_X = [[1.0], [2.0], [3.0], [4.0]]
NOISY_Y = [1.0, 3.0, 4.0, 6.0]  # best fit: y = 1.6x - 0.5, R2 = 0.984615...


