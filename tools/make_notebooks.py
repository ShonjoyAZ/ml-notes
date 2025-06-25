"""Generate the ten teaching notebooks in ``notebooks/``.

Each notebook is plain nbformat 4 JSON built from ``(text, "md" | "code")``
pairs.  Regenerate everything with::

    python3 tools/make_notebooks.py

The script is deterministic: cell ids, execution counts and sources stay the
same between runs, so diffs stay readable in review.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"

BOOTSTRAP = '''import sys
from pathlib import Path

SRC = Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mlnotes

print("mlnotes", mlnotes.__version__, "loaded from", Path(mlnotes.__file__).parent.parent)'''

METADATA = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.11.0",
    },
}


def _source(text: str) -> list[str]:
    """Split cell text into the line list nbformat expects."""
    lines = text.strip("\n").split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def build(cells: Iterable[tuple[str, str]], prefix: str) -> dict:
    """Assemble a notebook document from ``(text, kind)`` pairs."""
    result: list[dict] = []
    execution_count = 0
    for index, (text, kind) in enumerate(cells, start=1):
        cell_id = f"{prefix}-{index:02d}"
        if kind == "md":
            result.append(
                {
                    "cell_type": "markdown",
                    "id": cell_id,
                    "metadata": {},
                    "source": _source(text),
                }
            )
        elif kind == "code":
            execution_count += 1
            result.append(
                {
                    "cell_type": "code",
                    "execution_count": execution_count,
                    "id": cell_id,
                    "metadata": {},
                    "outputs": [],
                    "source": _source(text),
                }
            )
        else:  # pragma: no cover - guards typos in the cell lists
            raise ValueError(f"unknown cell kind {kind!r}")
    return {
        "cells": result,
        "metadata": METADATA,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def nb01() -> list[tuple[str, str]]:
    return [
        (
            r"""# 01 · Linear regression from scratch

Ordinary least squares is the "hello world" of supervised learning: fit a line
through points by minimising squared error. In this notebook we derive the
solution two ways -- with the single-feature closed form and with the
normal equation -- and check both against `mlnotes.LinearRegression`.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Why least squares has a closed-form solution
- How to build $X^T X$ and $X^T y$ with plain Python loops
- Reading coefficients as "score points per extra hour of study"
- How to score a fit with $R^2$ and mean squared error

Nothing here needs numpy; every sum is an explicit loop you can read.""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. The dataset

Eight students, hours studied versus exam score. We keep `X` as a matrix of
one column so the same code path works for many features later.""",
            "md",
        ),
        (
            r"""X = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]]
y = [52.0, 55.0, 61.0, 65.0, 68.0, 74.0, 76.0, 83.0]

pairs = [(row[0], target) for row, target in zip(X, y)]
mean_x = sum(x for x, _ in pairs) / len(pairs)
mean_y = sum(target for _, target in pairs) / len(pairs)
print(f"n = {len(pairs)}, mean hours = {mean_x:.3f}, mean score = {mean_y:.3f}")""",
            "code",
        ),
        (
            r"""## 2. Closed form for one feature

With a single feature the least squares slope is

$$\hat{\beta}_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2},
\qquad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$$""",
            "md",
        ),
        (
            r"""covariance = sum((x - mean_x) * (target - mean_y) for x, target in pairs)
variance = sum((x - mean_x) ** 2 for x, _ in pairs)
slope = covariance / variance
intercept = mean_y - slope * mean_x
print(f"hand-computed fit: score = {intercept:.4f} + {slope:.4f} * hours")""",
            "code",
        ),
        (
            r"""## 3. The same fit from `mlnotes`

`LinearRegression` solves the normal equation with Gaussian elimination and
partial pivoting, so it also handles several features at once.""",
            "md",
        ),
        (
            r"""from mlnotes import LinearRegression, StandardScaler
from mlnotes.metrics import mae, mse, r2

model = LinearRegression().fit(X, y)
print(f"model coef_     : {model.coef_[0]:.4f}")
print(f"model intercept_: {model.intercept_:.4f}")
print(f"predictions     : {[round(value, 2) for value in model.predict(X)]}")
print(f"R2              : {model.score(X, y):.6f}")
print(f"MSE             : {mse(y, model.predict(X)):.4f}")
print(f"MAE             : {mae(y, model.predict(X)):.4f}")

assert abs(model.coef_[0] - slope) < 1e-9
assert abs(model.intercept_ - intercept) < 1e-9
assert abs(model.score(X, y) - r2(y, model.predict(X))) < 1e-12""",
            "code",
        ),
        (
            r"""## 4. What the coefficients mean

The slope is the marginal effect: each extra hour of study is associated with
about `slope` more points. The intercept is the prediction for zero study
hours -- only meaningful if a zero row is inside the data's range, which here
it is not, so treat it as a fitting artefact rather than a policy statement.""",
            "md",
        ),
        (
            r"""## 5. Residuals

A residual is `observed - predicted`. Plotting them (or just looking at the
signs) tells you whether the line misses systematically.""",
            "md",
        ),
        (
            r"""predictions = model.predict(X)
residuals = [target - prediction for target, prediction in zip(y, predictions)]

print(f"{'hours':>6} {'score':>7} {'pred':>8} {'residual':>9}")
for (hours, score), prediction, residual in zip(pairs, predictions, residuals):
    print(f"{hours:>6.1f} {score:>7.1f} {prediction:>8.3f} {residual:>9.3f}")
print(f"sum of residuals: {sum(residuals):+.3e}")""",
            "code",
        ),
        (
            r"""## 6. Two features

Adding a second feature means the normal equation has two unknowns. The maths
is unchanged, only the matrices grow: we solve `(X^T X) w = X^T y` for both
weights plus the intercept at once.""",
            "md",
        ),
        (
            r"""X_two = [
    [1.0, 0.5],
    [2.0, 1.5],
    [3.0, 1.0],
    [4.0, 3.0],
    [5.0, 2.5],
    [6.0, 4.0],
]
y_two = [50.0, 57.0, 62.0, 72.0, 74.0, 84.0]

model_two = LinearRegression().fit(X_two, y_two)
print(f"coef_       : [{model_two.coef_[0]:.3f}, {model_two.coef_[1]:.3f}]")
print(f"intercept_  : {model_two.intercept_:.3f}")
print(f"R2          : {model_two.score(X_two, y_two):.6f}")

scaled = StandardScaler().fit_transform(X_two)
model_scaled = LinearRegression().fit(scaled, y_two)
print(f"R2 (scaled) : {model_scaled.score(scaled, y_two):.6f}  # scaling never changes fit quality")""",
            "code",
        ),
        (
            r"""## 7. When least squares is fragile

The normal equation inverts $X^T X$. If two features are (nearly) collinear,
that matrix becomes singular and `LinearRegression` raises instead of returning
garbage coefficients. Try it:""",
            "md",
        ),
        (
            r"""collinear_X = [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]]
try:
    LinearRegression().fit(collinear_X, [1.0, 2.0, 3.0, 4.0])
except ValueError as error:
    print("refused to fit:", error)""",
            "code",
        ),
        (
            r"""## Exercises

1. Add a third feature and confirm the intercept still equals
   $\bar{y} - \sum \hat{\beta}_j \bar{x}_j$ (within rounding).
2. Fit without an intercept (`fit_intercept=False`) on the collinear data and
   explain why a solution now exists.
3. Corrupt one label by +40 points and watch $R^2$ collapse -- then remove that
   row and see it recover.
4. Implement `predict` yourself from `coef_` and `intercept_` and assert it
   matches `model.predict(X)`.""",
            "md",
        ),
    ]


def nb02() -> list[tuple[str, str]]:
    return [
        (
            r"""# 02 · Gradient descent

When a model has no closed form (logistic regression, neural networks) we
descend the loss surface instead of solving equations. This notebook studies
the mechanics on problems where we already know the answer, so every step is
checkable.""",
            "md",
        ),
        (
            r"""## What you'll learn

- The update rule $w \leftarrow w - \alpha \nabla L(w)$ on a one-parameter loss
- How the learning rate controls convergence, oscillation and divergence
- Why standardising features keeps gradient descent stable
- How to read a loss curve""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. A one-parameter warm-up

Minimise $f(w) = (w - 3)^2 + 1$. The gradient is $2(w - 3)$, so the minimum is
at $w = 3$ with value $1$.""",
            "md",
        ),
        (
            r"""def f(w):
    return (w - 3.0) ** 2 + 1.0


