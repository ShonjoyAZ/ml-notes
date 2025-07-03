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


def gradient(w):
    return 2.0 * (w - 3.0)


w = 0.0
history = [w]
for step in range(25):
    w = w - 0.1 * gradient(w)
    history.append(w)

print(f"after 25 steps: w = {w:.9f}, f(w) = {f(w):.9f}")
print(f"first five iterates: {[round(value, 4) for value in history[:5]]}")""",
            "code",
        ),
        (
            r"""## 2. Linear regression by gradient descent

For $L(w) = \frac{1}{n}\sum (\hat{y}_i - y_i)^2$ the gradient is
$\frac{2}{n} X^T (\hat{y} - y)$. `LinearRegression(method="gd")` runs exactly
that loop and records the loss after every step.""",
            "md",
        ),
        (
            r"""from mlnotes import LinearRegression

X = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
y = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]  # y = 2x + 1

gd = LinearRegression(method="gd", learning_rate=0.02, n_iters=5000).fit(X, y)
normal = LinearRegression().fit(X, y)
print(f"gd    : coef={gd.coef_[0]:.6f} intercept={gd.intercept_:.6f} steps={gd.n_iter_}")
print(f"normal: coef={normal.coef_[0]:.6f} intercept={normal.intercept_:.6f}")
print(f"loss  : first={gd.loss_history_[0]:.4f} last={gd.loss_history_[-1]:.3e}")""",
            "code",
        ),
        (
            r"""## 3. Learning rate matters

Too small and you crawl; too large and the iterates bounce or explode. The
same data, three step sizes:""",
            "md",
        ),
        (
            r"""for learning_rate in (0.001, 0.02, 0.2, 0.6):
    try:
        model = LinearRegression(
            method="gd", learning_rate=learning_rate, n_iters=500
        ).fit(X, y)
        loss = model.loss_history_[-1]
        verdict = "converged" if loss < 1e-6 else "still crawling"
        print(f"alpha={learning_rate:<6} steps={model.n_iter_:<4} final loss={loss:<12.6g} {verdict}")
    except OverflowError:
        print(f"alpha={learning_rate:<6} diverged to infinity")""",
            "code",
        ),
        (
            r"""## 4. Scale changes the picture

Gradient descent takes the same step size in every direction. If one feature
ranges 0-1 and another 0-10000, the loss surface is a canyon: the step that is
safe for one axis is either useless or explosive for the other. Standardising
turns the canyon back into a bowl.""",
            "md",
        ),
        (
            r"""from mlnotes import StandardScaler

X_wide = [[0.5, 12000.0], [1.0, 18000.0], [1.5, 25000.0], [2.0, 31000.0], [2.5, 36000.0]]
y_wide = [10.0, 14.0, 20.0, 24.0, 29.0]

raw = LinearRegression(method="gd", learning_rate=0.001, n_iters=2000).fit(X_wide, y_wide)
print(f"raw features    : final loss = {raw.loss_history_[-1]:.4g}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_wide)
scaled = LinearRegression(method="gd", learning_rate=0.1, n_iters=2000).fit(X_scaled, y_wide)
print(f"scaled features : final loss = {scaled.loss_history_[-1]:.4g}")""",
            "code",
        ),
        (
            r"""## 5. Plotting the loss curve

The curve should be monotonically decreasing and flatten out. A curve that
turns upward means the step size is too large. (This cell needs matplotlib,
listed in `requirements.txt`.)""",
            "md",
        ),
        (
            r"""# Plotting needs matplotlib (see requirements.txt).
import matplotlib.pyplot as plt

for learning_rate, colour in ((0.01, "tab:blue"), (0.05, "tab:orange"), (0.2, "tab:green")):
    model = LinearRegression(method="gd", learning_rate=learning_rate, n_iters=400).fit(X, y)
    plt.plot(model.loss_history_, label=f"alpha={learning_rate}", color=colour)

plt.yscale("log")
plt.xlabel("iteration")
plt.ylabel("mean squared error")
plt.title("Gradient descent on y = 2x + 1")
plt.legend()
plt.show()""",
            "code",
        ),
        (
            r"""## 6. Stopping rules

Three common options, in increasing sophistication:

1. Fixed budget: run `n_iters` steps (what we did above).
2. Absolute improvement: stop when the loss changes less than `tol`.
3. Gradient norm: stop when $\lVert \nabla L \rVert$ is tiny.

`LinearRegression` uses (2) via the `tol` argument, so a converged fit reports
`n_iter_` smaller than `n_iters`.""",
            "md",
        ),
        (
            r"""loose = LinearRegression(method="gd", learning_rate=0.05, n_iters=10000, tol=1e-9).fit(X, y)
tight = LinearRegression(method="gd", learning_rate=0.05, n_iters=10000, tol=0.0).fit(X, y)
print(f"tol=1e-9 stopped after {loose.n_iter_} steps")
print(f"tol=0    ran all    {tight.n_iter_} steps")""",
            "code",
        ),
        (
            r"""## Exercises

1. Derive the gradient for mean absolute error and note why it is not
   differentiable at zero.
2. Find the largest learning rate that still converges on this dataset (binary
   search between 0.2 and 1.0).
3. Add momentum ($v \leftarrow \beta v + \nabla L$, $w \leftarrow w - \alpha v$)
   and count the steps needed to reach a loss of `1e-9`.
4. Repeat section 4 without scaling but with per-feature learning rates and
   explain why that is equivalent to standardising.""",
            "md",
        ),
    ]


def nb03() -> list[tuple[str, str]]:
    return [
        (
            r"""# 03 · Logistic regression

Linear regression predicts unbounded numbers; classification needs
probabilities in $(0, 1)$. Logistic regression squashes a linear score through
the sigmoid and fits it by minimising log loss.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Why the sigmoid is the natural link from scores to probabilities
- What log loss penalises that accuracy does not
- Choosing a decision threshold from probabilities
- Reading `coef_` as log-odds per unit of feature""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. The sigmoid, reimplemented

$\sigma(z) = \frac{1}{1 + e^{-z}}$. The two-branch implementation below avoids
`exp` overflow for large negative $z$.""",
            "md",
        ),
        (
            r"""import math


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


for z in (-6.0, -1.0, 0.0, 1.0, 6.0):
    print(f"sigma({z:>5}) = {sigmoid(z):.6f}")""",
            "code",
        ),
        (
            r"""## 2. Log loss punishes confident mistakes

$$L = -\frac{1}{n}\sum \left[ y_i \log p_i + (1 - y_i)\log(1 - p_i) \right]$$

A model that says 0.99 for a positive example pays almost nothing; saying 0.01
for that same example costs about 4.6 nats.""",
            "md",
        ),
        (
            r"""from mlnotes import log_loss

cases = [
    ("confident + right", [1, 0], [0.99, 0.01]),
    ("unsure", [1, 0], [0.51, 0.49]),
    ("confident + wrong", [1, 0], [0.01, 0.99]),
]
for label, truth, probabilities in cases:
    print(f"{label:<20} log loss = {log_loss(truth, probabilities):.6f}")""",
            "code",
        ),
        (
            r"""## 3. A separable training set

Two features: study hours and attendance. The label is "passed". We standardise
before fitting because raw hours and percentages live on different scales.""",
            "md",
        ),
        (
            r"""from mlnotes import LogisticRegression, StandardScaler

X = [
    [1.0, 0.55], [2.0, 0.60], [2.5, 0.62], [3.0, 0.58],
    [4.0, 0.75], [5.0, 0.80], [6.0, 0.78], [7.0, 0.90],
]
y = [0, 0, 0, 0, 1, 1, 1, 1]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(learning_rate=0.5, n_iters=3000).fit(X_scaled, y)
print(f"coef_ (log-odds) : {[round(value, 4) for value in model.coef_]}")
print(f"intercept_       : {model.intercept_:.4f}")
print(f"accuracy         : {model.score(X_scaled, y):.4f}")
print(f"probabilities    : {[round(p, 4) for p in model.predict_proba(X_scaled)]}")""",
            "code",
        ),
        (
            r"""## 4. Thresholds are a product decision

The default 0.5 treats both error types as equally costly. If a false negative
is expensive (missed fraud, missed illness), lower the threshold.""",
            "md",
        ),
        (
            r"""from mlnotes import confusion_matrix, f1, precision, recall

probabilities = model.predict_proba(X_scaled)
print(f"{'threshold':>9} {'tp/fp/fn/tn':>14} {'precision':>10} {'recall':>7} {'f1':>7}")
for threshold in (0.2, 0.4, 0.5, 0.6, 0.8):
    labels = model.predict(X_scaled, threshold=threshold)
    matrix = confusion_matrix(y, labels)
    tp = matrix[1][1]
    fp = matrix[0][1]
    fn = matrix[1][0]
    tn = matrix[0][0]
    print(
        f"{threshold:>9.2f} {tp:>5}/{fp:>2}/{fn:>2}/{tn:<3} "
        f"{precision(y, labels):>10.4f} {recall(y, labels):>7.4f} {f1(y, labels):>7.4f}"
    )""",
            "code",
        ),
        (
            r"""## 5. Regularisation and the divergence trap

With perfectly separable data the maximum-likelihood weights grow without
bound (each extra step buys a little more confidence). L2 regularisation caps
them. Compare the coefficient magnitudes:""",
            "md",
        ),
        (
            r"""plain = LogisticRegression(learning_rate=0.5, n_iters=3000).fit(X_scaled, y)
penalised = LogisticRegression(learning_rate=0.5, n_iters=3000, l2=0.05).fit(X_scaled, y)
print(f"no penalty : |coef| = {abs(plain.coef_[0]):.4f}")
print(f"l2=0.05    : |coef| = {abs(penalised.coef_[0]):.4f}")
print(f"calmer probabilities: {[round(p, 3) for p in penalised.predict_proba(X_scaled)]}")""",
            "code",
        ),
        (
            r"""## 6. Class imbalance and accuracy

Accuracy hides rare-class failure. If 95% of rows are negative, predicting
"negative" always scores 0.95 while being useless. Always report precision,
recall and the confusion matrix together.""",
            "md",
        ),
        (
            r"""imbalanced = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
lazy = [0] * 10
from mlnotes import accuracy

print(f"accuracy of 'always negative': {accuracy(imbalanced, lazy):.2f}")
print(f"recall of 'always negative'  : {recall(imbalanced, lazy):.2f}")
print(f"confusion matrix             : {confusion_matrix(imbalanced, lazy)}")""",
            "code",
        ),
        (
            r"""## Exercises

1. Rewrite `fit` using Newton's method and compare the number of iterations to
   gradient descent on this dataset.
2. Convert the coefficients back to the original feature scale (undo the
   standardisation) and confirm predictions are unchanged.
3. Add class weights so a false negative costs three times a false positive,
   then re-fit and inspect the new threshold table.
4. Build the ROC curve from `predict_proba` with 20 thresholds and check the
   area matches `mlnotes.roc_auc`.""",
            "md",
        ),
    ]


def nb04() -> list[tuple[str, str]]:
    return [
        (
            r"""# 04 · k-nearest neighbours

KNN is the simplest non-parametric classifier: to label a point, look at the
labels of its `k` closest training points and take a vote. There is no training
phase at all -- all the work happens at prediction time.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Implementing KNN with dictionaries and sorting, no libraries
- Why distance-weighted voting helps with uneven density
- Why feature scaling decides whether KNN works at all
- Picking `k` with leave-one-out cross-validation""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. Distance

Euclidean distance is the $L_2$ norm of the difference vector. We compare
squared distances while sorting to skip the square root, then take the root
only for display.""",
            "md",
        ),
        (
            r"""def squared_distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


