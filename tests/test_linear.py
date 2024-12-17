"""Linear regression: normal equation, gradient descent and validation."""

from __future__ import annotations

import unittest

from mlnotes.linear import LinearRegression, solve_linear_system
from mlnotes.metrics import r2

EXACT_X = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
EXACT_Y = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]  # y = 2x + 1

NOISY_X = [[1.0], [2.0], [3.0], [4.0]]
NOISY_Y = [1.0, 3.0, 4.0, 6.0]  # best fit: y = 1.6x - 0.5, R2 = 0.984615...


class TestLinearRegression(unittest.TestCase):
    def test_normal_equation_recovers_exact_line(self):
        model = LinearRegression().fit(EXACT_X, EXACT_Y)
        self.assertAlmostEqual(model.coef_[0], 2.0, places=9)
        self.assertAlmostEqual(model.intercept_, 1.0, places=9)
        self.assertAlmostEqual(model.score(EXACT_X, EXACT_Y), 1.0, places=12)

    def test_gradient_descent_matches_normal_equation(self):
        model = LinearRegression(
            method="gd", learning_rate=0.02, n_iters=5000
        ).fit(EXACT_X, EXACT_Y)
        # Batch gradient descent converges asymptotically, so allow 1e-4.
        self.assertAlmostEqual(model.coef_[0], 2.0, places=4)
        self.assertAlmostEqual(model.intercept_, 1.0, places=4)
        self.assertGreater(model.n_iter_, 100)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])
        self.assertLessEqual(len(model.loss_history_), model.n_iter_)

    def test_two_features_recover_known_plane(self):
        X = [[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 1.0], [4.0, 5.0]]
        y = [3.0 + 2 * a - 1 * b for a, b in X]
        model = LinearRegression().fit(X, y)
        self.assertAlmostEqual(model.coef_[0], 2.0, places=9)
        self.assertAlmostEqual(model.coef_[1], -1.0, places=9)
        self.assertAlmostEqual(model.intercept_, 3.0, places=9)
        self.assertAlmostEqual(model.r2(X, y), 1.0, places=10)

    def test_noisy_fit_reports_reference_r2(self):
        model = LinearRegression().fit(NOISY_X, NOISY_Y)
        self.assertAlmostEqual(model.coef_[0], 1.6, places=9)
        self.assertAlmostEqual(model.intercept_, -0.5, places=9)
        self.assertAlmostEqual(model.score(NOISY_X, NOISY_Y), 0.9846153846153847, places=10)
        self.assertAlmostEqual(
            model.score(NOISY_X, NOISY_Y), r2(NOISY_Y, model.predict(NOISY_X)), places=12
        )
        self.assertAlmostEqual(model.r2(NOISY_X, NOISY_Y), model.score(NOISY_X, NOISY_Y))

    def test_fit_without_intercept(self):
        X = [[1.0], [2.0], [3.0], [4.0]]
        y = [2.0, 4.0, 6.0, 8.0]
        model = LinearRegression(fit_intercept=False).fit(X, y)
        self.assertEqual(model.intercept_, 0.0)
        self.assertAlmostEqual(model.coef_[0], 2.0, places=9)

    def test_predict_returns_plain_floats(self):
        model = LinearRegression().fit(EXACT_X, EXACT_Y)
        predictions = model.predict([[7.0], [8.0]])
        self.assertEqual(len(predictions), 2)
        self.assertTrue(all(isinstance(value, float) for value in predictions))
        self.assertAlmostEqual(predictions[0], 15.0, places=9)

    def test_predict_before_fit_raises(self):
        with self.assertRaises(ValueError):
            LinearRegression().predict([[1.0]])

    def test_feature_count_mismatch_raises(self):
        model = LinearRegression().fit(EXACT_X, EXACT_Y)
        with self.assertRaises(ValueError):
            model.predict([[1.0, 2.0]])

    def test_ragged_and_empty_inputs_raise(self):
        with self.assertRaises(ValueError):
            LinearRegression().fit([[1.0, 2.0], [3.0]], [1.0, 2.0])
        with self.assertRaises(ValueError):
            LinearRegression().fit([], [])
        with self.assertRaises(ValueError):
            LinearRegression().fit([[1.0], [2.0]], [1.0])

    def test_invalid_constructor_arguments_raise(self):
        with self.assertRaises(ValueError):
            LinearRegression(method="magic")
        with self.assertRaises(ValueError):
            LinearRegression(learning_rate=0.0)
        with self.assertRaises(ValueError):
            LinearRegression(n_iters=0)


class TestSolveLinearSystem(unittest.TestCase):
    def test_solves_two_by_two(self):
        solution = solve_linear_system([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
        self.assertAlmostEqual(solution[0], 1.0, places=12)
        self.assertAlmostEqual(solution[1], 3.0, places=12)

    def test_handles_row_swap(self):
        solution = solve_linear_system([[0.0, 1.0], [1.0, 0.0]], [4.0, 3.0])
        self.assertAlmostEqual(solution[0], 3.0, places=12)
        self.assertAlmostEqual(solution[1], 4.0, places=12)

    def test_singular_matrix_raises(self):
        with self.assertRaises(ValueError):
            solve_linear_system([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            solve_linear_system([], [])
        with self.assertRaises(ValueError):
            solve_linear_system([[1.0, 2.0]], [1.0])
        with self.assertRaises(ValueError):
            solve_linear_system([[1.0, 2.0], [3.0]], [1.0, 2.0])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
