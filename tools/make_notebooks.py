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


def distance(a, b):
    return squared_distance(a, b) ** 0.5


print("d((0,0), (3,4)) =", distance([0.0, 0.0], [3.0, 4.0]))
print("d((1,1), (1,1)) =", distance([1.0, 1.0], [1.0, 1.0]))""",
            "code",
        ),
        (
            r"""## 2. The classifier

Two details worth noticing:

- Ties in the vote are broken by sorting the labels, so results are
  reproducible run to run.
- Neighbours are weighted by $1/\text{distance}$ (exact matches get a very
  large weight) so a single close point can outvote several far ones.""",
            "md",
        ),
        (
            r"""class KNN:
    # k-nearest neighbours with distance-weighted voting.

    def __init__(self, k=3, weighted=True):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.weighted = weighted
        self.rows = []
        self.labels = []

    def fit(self, X, y):
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        self.rows = [list(map(float, row)) for row in X]
        self.labels = list(y)
        return self

    def neighbours(self, point):
        point = list(map(float, point))
        ranked = sorted(
            (distance(point, row), label) for row, label in zip(self.rows, self.labels)
        )
        return ranked[: self.k]

    def predict_one(self, point):
        votes = {}
        for gap, label in self.neighbours(point):
            weight = 1.0 / gap if (self.weighted and gap > 1e-12) else 1.0
            votes[label] = votes.get(label, 0.0) + weight
        return max(sorted(votes), key=lambda label: votes[label])

    def predict(self, X):
        return [self.predict_one(row) for row in X]


model = KNN(k=3).fit([[0.0], [1.0], [10.0], [11.0]], ["a", "a", "b", "b"])
print("predictions:", model.predict([[0.2], [10.5]]))
print("neighbours of 0.2:", model.neighbours([0.2]))""",
            "code",
        ),
        (
            r"""## 3. Accuracy on a small two-class problem

Fourteen hand-written rows, two features, two labels. We split once so the
accuracy below is measured on rows the model never saw at "fit" time (there is
no fitting, but the split still keeps us honest).""",
            "md",
        ),
        (
            r"""from mlnotes import accuracy, train_test_split

X = [
    [1.0, 1.2], [1.5, 1.8], [2.0, 1.0], [2.2, 2.4], [2.6, 1.9],
    [1.1, 2.6], [1.8, 3.0],
    [5.0, 5.1], [5.5, 4.6], [6.0, 5.6], [6.3, 4.9], [5.8, 6.2],
    [6.6, 5.4], [5.2, 4.2],
]
y = ["low", "low", "low", "low", "low", "low", "low", "high", "high", "high", "high", "high", "high", "high"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=11)
for k in (1, 3, 5):
    predictions = KNN(k=k).fit(X_train, y_train).predict(X_test)
    print(f"k={k}: accuracy={accuracy(y_test, predictions):.3f} predictions={predictions}")""",
            "code",
        ),
        (
            r"""## 4. Scaling decides everything

Below, the label depends only on **age**. Income is pure noise, but it is
measured in tens of thousands while age is measured in years. Unscaled
Euclidean distance is therefore dominated by income, and the neighbour vote is
effectively random. Standardise first and the signal comes back.""",
            "md",
        ),
        (
            r"""from mlnotes import StandardScaler

age = [22.0, 25.0, 28.0, 31.0, 34.0, 37.0, 40.0, 43.0, 46.0, 49.0, 52.0, 55.0]
income = [42000.0, 118000.0, 51000.0, 96000.0, 63000.0, 104000.0, 47000.0, 88000.0,
          56000.0, 121000.0, 69000.0, 92000.0]
X_mixed = [[a, b] for a, b in zip(age, income)]
y_mixed = [0 if a < 40 else 1 for a in age]

raw = KNN(k=1).fit(X_mixed, y_mixed)
print(f"raw      accuracy: {accuracy(y_mixed, raw.predict(X_mixed)):.3f}")

scaled_rows = StandardScaler().fit_transform(X_mixed)
scaled = KNN(k=1).fit(scaled_rows, y_mixed)
print(f"scaled   accuracy: {accuracy(y_mixed, scaled.predict(scaled_rows)):.3f}")""",
            "code",
        ),
        (
            r"""## 5. Choosing k with leave-one-out cross-validation

For every row, train on the others and predict it. The `k` with the best
average is the one to keep. Small `k` overfits noisy labels; large `k` smooths
away structure.""",
            "md",
        ),
        (
            r"""def leave_one_out_accuracy(X, y, k):
    hits = 0
    for index in range(len(X)):
        train_X = X[:index] + X[index + 1 :]
        train_y = y[:index] + y[index + 1 :]
        prediction = KNN(k=k).fit(train_X, train_y).predict_one(X[index])
        if prediction == y[index]:
            hits += 1
    return hits / len(X)


for k in range(1, 8):
    print(f"k={k}: LOO accuracy = {leave_one_out_accuracy(X, y, k):.3f}")""",
            "code",
        ),
        (
            r"""## Exercises

1. Add a `weights="uniform"` option and compare against distance weighting on
   the messy dataset from section 4.
2. Replace Euclidean distance with Manhattan distance and re-run the `k` sweep.
3. Implement a simple KD-tree for one dimension and confirm it returns the same
   neighbours as the brute-force version.
4. Time `predict` on 10,000 training rows and explain the complexity in terms of
   `n` and `d`.""",
            "md",
        ),
    ]


def nb05() -> list[tuple[str, str]]:
    return [
        (
            r"""# 05 · Decision trees

A decision tree asks a sequence of yes/no questions about features. Each split
is chosen to make the resulting groups as "pure" as possible, measured by gini
impurity or entropy.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Computing gini and entropy by hand
- How information gain picks a split
- Growing a tree with `mlnotes.DecisionTreeClassifier` and reading it
- Why depth limits are the main regularisation knob
- The greedy trap: XOR data needs two features at once""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. Impurity

$$G = 1 - \sum_k p_k^2 \qquad H = -\sum_k p_k \log_2 p_k$$

A pure node scores 0 for both. For a 50/50 two-class node gini is 0.5 and
entropy is 1 bit.""",
            "md",
        ),
        (
            r"""from mlnotes import entropy, gini

for labels in ([0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 2], [0, 0, 0, 1]):
    print(f"{str(labels):<16} gini={gini(labels):.4f} entropy={entropy(labels):.4f}")""",
            "code",
        ),
        (
            r"""## 2. Information gain per feature

Gain is the impurity of the parent minus the weighted impurity of the children.
The play-tennis table from the textbooks: does the weather forecast let us
predict whether we play?""",
            "md",
        ),
        (
            r"""X = [
    ["sunny", "hot", "high", "weak"],
    ["sunny", "hot", "high", "strong"],
    ["overcast", "hot", "high", "weak"],
    ["rain", "mild", "high", "weak"],
    ["rain", "cool", "normal", "weak"],
    ["rain", "cool", "normal", "strong"],
    ["overcast", "cool", "normal", "strong"],
    ["sunny", "mild", "high", "weak"],
    ["sunny", "cool", "normal", "weak"],
    ["rain", "mild", "normal", "weak"],
    ["sunny", "mild", "normal", "strong"],
    ["overcast", "mild", "high", "strong"],
    ["overcast", "hot", "normal", "weak"],
    ["rain", "mild", "high", "strong"],
]
y = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes", "yes", "no"]
features = ["outlook", "temperature", "humidity", "wind"]

from mlnotes import information_gain

for index, name in enumerate(features):
    column = [row[index] for row in X]
    gain = information_gain(y, column, criterion="entropy")
    print(f"{name:<12} gain = {gain:.4f} bits")""",
            "code",
        ),
        (
            r"""## 3. Fit the tree

`DecisionTreeClassifier` splits repeatedly (multiway, ID3 style) until the node
is pure or a limit stops it. `export_text` shows the learned questions.""",
            "md",
        ),
        (
            r"""from mlnotes import DecisionTreeClassifier

tree = DecisionTreeClassifier(criterion="entropy", max_depth=4).fit(X, y)
print(tree.export_text(features))
print()
print(f"depth={tree.depth} leaves={tree.n_leaves} train accuracy={tree.score(X, y):.3f}")
print("feature importances:", {name: round(w, 3) for name, w in zip(features, tree.feature_importances_)})""",
            "code",
        ),
        (
            r"""## 4. Depth is the regularisation knob

Below we generate a noisy dataset (a rule plus flips) and grow trees of
increasing depth. Training accuracy always rises; the honest number is the
held-out accuracy, which peaks and then falls.""",
            "md",
        ),
        (
            r"""import random

from mlnotes import train_test_split

rng = random.Random(7)
noisy_X = []
noisy_y = []
for _ in range(60):
    first = rng.choice(["a", "b", "c"])
    second = rng.choice(["x", "y"])
    label = "yes" if (first in ("a", "b") and second == "x") else "no"
    if rng.random() < 0.2:  # 20% label noise
        label = "no" if label == "yes" else "yes"
    noisy_X.append([first, second])
    noisy_y.append(label)

train_X, test_X, train_y, test_y = train_test_split(
    noisy_X, noisy_y, test_size=0.3, random_state=3
)

print(f"{'depth':>5} {'train':>7} {'test':>7}")
for depth in range(0, 6):
    candidate = DecisionTreeClassifier(max_depth=depth).fit(train_X, train_y)
    print(f"{depth:>5} {candidate.score(train_X, train_y):>7.3f} {candidate.score(test_X, test_y):>7.3f}")""",
            "code",
        ),
        (
            r"""## 5. The greedy limitation

Consider XOR: "yes" only when the two features differ. Neither feature alone
reduces impurity, so a greedy tree sees zero gain and stops at a single leaf --
even though depth two would fit perfectly. Real-world continuous features avoid
this by splitting on thresholds instead of values.""",
            "md",
        ),
        (
            r"""xor_X = [["sunny", "hot"], ["sunny", "cool"], ["rain", "hot"], ["rain", "cool"]]
xor_y = ["no", "yes", "yes", "no"]

greedy = DecisionTreeClassifier().fit(xor_X, xor_y)
print(f"depth={greedy.depth} leaves={greedy.n_leaves} accuracy={greedy.score(xor_X, xor_y):.3f}")
print("each single feature looks useless:", [
    round(information_gain(xor_y, [row[i] for row in xor_X]), 4) for i in range(2)
])""",
            "code",
        ),
        (
            r"""## Exercises

1. Add a `min_impurity_decrease` argument so splits below a gain threshold are
   rejected, then re-run the depth sweep.
2. Switch to binary numeric splits on the humidity column (threshold at the
   midpoint between sorted values) and check the XOR case disappears.
3. Implement `predict_proba` by returning the class distribution of the leaf.
4. Compare gini and entropy for every candidate split in the noisy dataset and
   report whether the chosen root feature ever differs.""",
            "md",
        ),
    ]


def nb06() -> list[tuple[str, str]]:
    return [
        (
            r"""# 06 · Random forests

One deep tree memorises its training data and changes wildly if you reorder the
rows. A random forest fixes both problems by averaging many deliberately
different trees: bootstrap the rows, subsample the features, vote.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Bootstrapping rows and subsampling features
- Building a forest on top of `mlnotes.DecisionTreeClassifier`
- Why averaging reduces variance without touching bias much
- Reading out-of-bag accuracy as a free validation set""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. A noisy dataset worth averaging over

Thirty rows, three features, a rule that mixes them, plus 25% flipped labels. A
single deep tree will chase the noise; a forest should be steadier.""",
            "md",
        ),
        (
            r"""import random
from mlnotes import DecisionTreeClassifier, train_test_split

rng = random.Random(2024)
rows = []
labels = []
for _ in range(120):
    first = rng.randrange(4)
    second = rng.randrange(4)
    third = rng.choice(["p", "q"])
    label = "win" if (first + second > 3 and third == "q") else "lose"
    if rng.random() < 0.25:
        label = "lose" if label == "win" else "win"
    rows.append([first, second, third])
    labels.append(label)

train_X, test_X, train_y, test_y = train_test_split(rows, labels, test_size=0.3, random_state=5)
print(f"train={len(train_X)} rows, test={len(test_X)} rows")
print(f"majority baseline: {max(train_y.count('win'), train_y.count('lose')) / len(train_y):.3f}")""",
            "code",
        ),
        (
            r"""## 2. Bootstrap sampling

Draw `n` rows with replacement. On average about 63% of the original rows
appear; the rest are "out of bag" and act as a validation set for that tree.""",
            "md",
        ),
        (
            r"""def bootstrap(X, y, rng):
    indices = [rng.randrange(len(X)) for _ in range(len(X))]
    return [X[i] for i in indices], [y[i] for i in indices]


sample_X, sample_y = bootstrap(train_X, train_y, random.Random(1))
print(f"bootstrapped {len(sample_X)} rows (with duplicates)")
print(f"unique rows in the sample: {len({tuple(row) for row in sample_X})} "
      f"of {len({tuple(row) for row in train_X})} distinct patterns")""",
            "code",
        ),
        (
            r"""## 3. The forest

Each tree sees a random subset of features (`max_features`) and a random subset
of rows. Predictions are combined by majority vote.""",
            "md",
        ),
        (
            r"""class RandomForest:
    def __init__(self, n_trees=25, max_features=None, max_depth=None, random_state=0):
        if n_trees < 1:
            raise ValueError("n_trees must be at least 1")
        self.n_trees = n_trees
        self.max_features = max_features
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees = []
        self.feature_sets = []
        self.oob_predictions = []

    def fit(self, X, y):
        rng = random.Random(self.random_state)
        n_features = len(X[0])
        width = self.max_features or max(1, int(n_features ** 0.5))
        width = min(width, n_features)
        self.trees = []
        self.feature_sets = []
        oob = [[] for _ in range(len(X))]

        for _ in range(self.n_trees):
            sample_X, sample_y = bootstrap(X, y, rng)
            chosen = sorted(rng.sample(range(n_features), width))
            tree = DecisionTreeClassifier(max_depth=self.max_depth).fit(
                [[row[j] for j in chosen] for row in sample_X], sample_y
            )
            self.trees.append(tree)
            self.feature_sets.append(chosen)

            in_bag = {id(row) for row in sample_X}
            for index, row in enumerate(X):
                if id(row) not in in_bag:
                    oob[index].append(
                        tree.predict([[row[j] for j in chosen]])[0]
                    )
        self.oob_predictions = oob
        return self

    def predict_one(self, row):
        votes = {}
        for tree, chosen in zip(self.trees, self.feature_sets):
            label = tree.predict([[row[j] for j in chosen]])[0]
            votes[label] = votes.get(label, 0) + 1
        return max(sorted(votes), key=lambda label: votes[label])

    def predict(self, X):
        return [self.predict_one(row) for row in X]

    def score(self, X, y):
        predictions = self.predict(X)
        return sum(1 for truth, guess in zip(y, predictions) if truth == guess) / len(y)

    def oob_accuracy(self, y):
        hits = 0
        counted = 0
        for votes, truth in zip(self.oob_predictions, y):
            if not votes:
                continue
            counts = {}
            for label in votes:
                counts[label] = counts.get(label, 0) + 1
            prediction = max(sorted(counts), key=lambda label: counts[label])
            counted += 1
            hits += prediction == truth
        return hits / counted if counted else float("nan")


from mlnotes import accuracy

single = DecisionTreeClassifier().fit(train_X, train_y)
forest = RandomForest(n_trees=25, max_features=2, random_state=0).fit(train_X, train_y)

print(f"single tree : train={single.score(train_X, train_y):.3f} test={single.score(test_X, test_y):.3f}")
print(f"forest      : train={forest.score(train_X, train_y):.3f} test={forest.score(test_X, test_y):.3f}")
print(f"forest OOB  : {forest.oob_accuracy(train_y):.3f}")""",
            "code",
        ),
        (
            r"""## 4. Averaging tames the seed

One tree's test accuracy jumps around depending on the data order. A forest
averages many orders, so its accuracy is far more stable. Watch the spread over
five seeds:""",
            "md",
        ),
        (
            r"""single_scores = []
forest_scores = []
for seed in range(5):
    tree = DecisionTreeClassifier().fit(train_X, train_y)
    single_scores.append(tree.score(test_X, test_y))
    bagged = RandomForest(n_trees=25, max_features=2, random_state=seed).fit(train_X, train_y)
    forest_scores.append(bagged.score(test_X, test_y))

def spread(values):
    return max(values) - min(values)

print(f"single tree test accuracy: {[round(v, 3) for v in single_scores]} spread={spread(single_scores):.3f}")
print(f"forest      test accuracy: {[round(v, 3) for v in forest_scores]} spread={spread(forest_scores):.3f}")""",
            "code",
        ),
        (
            r"""## 5. More trees, diminishing returns

Error falls roughly like $1/\sqrt{T}$ for $T$ independent trees. Past a few
dozen the curve flattens while prediction time keeps growing linearly.""",
            "md",
        ),
        (
            r"""for n_trees in (1, 5, 10, 25, 60):
    model = RandomForest(n_trees=n_trees, max_features=2, random_state=1).fit(train_X, train_y)
    print(f"trees={n_trees:<3} test={model.score(test_X, test_y):.3f} oob={model.oob_accuracy(train_y):.3f}")""",
            "code",
        ),
        (
            r"""## Exercises

1. Track out-of-bag predictions by row index instead of `id(row)` and confirm
   the estimate is unchanged.
2. Add `max_depth` sweeps and show that shallow trees in a forest can beat deep
   ones.
3. Weight each tree's vote by its out-of-bag accuracy and compare.
4. Report feature importances averaged across the forest and check whether the
   noisy `third` feature is ranked last.""",
            "md",
        ),
    ]


def nb07() -> list[tuple[str, str]]:
    return [
        (
            r"""# 07 · k-means clustering

Clustering is learning without labels. k-means alternates two steps until
nothing moves: assign every point to its nearest centroid, then move each
centroid to the mean of its points.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Lloyd's algorithm on paper, then in code
- Why k-means++ initialisation beats random picks
- Reading inertia as a clustering cost
- Using the elbow plot to choose `k`""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. Lloyd's algorithm by hand (1-D)

Six points, two obvious groups. Start with centroids at 1 and 12 and alternate
two steps: **assign** each point to its nearest centroid, then **move** each
centroid to the mean of its points. Stop when the assignments stop changing.""",
            "md",
        ),
        (
            r"""points = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]


def assign(points, centroids):
    return [min(range(len(centroids)), key=lambda i: abs(p - centroids[i])) for p in points]


def update(points, labels, k):
    moved = []
    for index in range(k):
        members = [p for p, label in zip(points, labels) if label == index]
        moved.append(sum(members) / len(members) if members else float("nan"))
    return moved


def inertia(points, centroids, labels):
    return sum((p - centroids[label]) ** 2 for p, label in zip(points, labels))


centroids = [1.0, 12.0]
previous_labels = None
for step in range(1, 11):
    labels = assign(points, centroids)
    cost = inertia(points, centroids, labels)
    print(f"step {step}: labels={labels} centroids={[round(c, 3) for c in centroids]} inertia={cost:.3f}")
    if labels == previous_labels:
        print("converged: assignments stopped changing")
        break
    previous_labels = labels
    centroids = update(points, labels, 2)""",
            "code",
        ),
        (
            r"""## 2. The same job with `mlnotes.KMeans`

Three well separated blobs in 2-D, `k=3`. The reported inertia should be tiny
because each blob is compact relative to the gaps between them.""",
            "md",
        ),
        (
            r"""from mlnotes import KMeans

X = [
    [0.0, 0.0], [0.4, 0.2], [0.2, 0.5], [0.1, 0.1],
    [5.0, 5.0], [5.4, 4.8], [4.7, 5.2], [5.2, 5.1],
    [10.0, 0.0], [10.3, 0.4], [9.6, 0.6], [10.1, 0.2],
]

model = KMeans(n_clusters=3, random_state=7).fit(X)
print(f"inertia : {model.inertia_:.6f}")
print(f"labels  : {model.labels_}")
print(f"iterations: {model.n_iter_}")
for index, centroid in enumerate(model.centroids_):
    print(f"centroid {index}: ({centroid[0]:.3f}, {centroid[1]:.3f})")""",
            "code",
        ),
        (
            r"""## 3. Why k-means++ initialisation

Uniformly sampling starting centroids can put two of them inside the same blob,
which strands a cluster. k-means++ picks each new centroid with probability
proportional to its squared distance from the nearest chosen one, so starts
spread out. `n_init=10` then keeps the best of ten runs.""",
            "md",
        ),
        (
            r"""from mlnotes import kmeans_plus_plus
import random

seeds = []
for seed in range(5):
    centroids = kmeans_plus_plus(X, 3, random.Random(seed))
    seeds.append(tuple(tuple(round(value, 2) for value in c) for c in centroids))
print("k-means++ starts across five seeds:")
for start in seeds:
    print("  ", start)

naive = KMeans(n_clusters=3, n_init=1, random_state=0).fit(X)
steady = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
print(f"n_init=1  inertia: {naive.inertia_:.6f}")
print(f"n_init=10 inertia: {steady.inertia_:.6f}")""",
            "code",
        ),
        (
            r"""## 4. Choosing k with the elbow method

Inertia always falls as `k` grows -- at `k = n` it is exactly zero. The useful
`k` is where the drop stops being dramatic. `elbow()` returns the numbers; plot
them to see the bend.""",
            "md",
        ),
        (
            r"""from mlnotes import elbow

curve = elbow(X, range(1, 7), random_state=7)
for k, inertia in curve:
    print(f"k={k}: inertia={inertia:.6f}")""",
            "code",
        ),
        (
            r"""# Plotting needs matplotlib (see requirements.txt).
import matplotlib.pyplot as plt

ks = [k for k, _ in curve]
inertias = [inertia for _, inertia in curve]
plt.plot(ks, inertias, marker="o")
plt.xlabel("k")
plt.ylabel("inertia")
plt.title("Elbow plot")
plt.xticks(ks)
plt.show()""",
            "code",
        ),
        (
            r"""## 5. Known limitations

- k-means assumes spherical, equally sized clusters; two moons or concentric
  rings will be cut in the wrong place.
- It is sensitive to scaling, so standardise features first.
- Every run with a different seed can land in a different local minimum, which
  is why `n_init` exists.""",
            "md",
        ),
        (
            r"""## Exercises

1. Run k-means on two concentric rings and describe the failure visually.
2. Implement the silhouette score and compare it with inertia as a way to pick
   `k`.
3. Cluster the income/age data from notebook 04 with and without standardising
   and explain the difference.
4. Replace the mean update with a median update and see which dataset benefits
   (hint: outliers).""",
            "md",
        ),
    ]


def nb08() -> list[tuple[str, str]]:
    return [
        (
            r"""# 08 · PCA and dimensionality reduction

Principal component analysis finds the directions along which the data varies
most, then lets you keep only the first few. Written out by hand it is just
standardisation, a covariance matrix, and an eigenvector search.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Building a covariance matrix from scratch
- Finding eigenvectors with power iteration and deflation
- Explained variance ratio as "how much information lives in this direction"
- Projecting data down and reconstructing it""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. Data with an obvious main axis

Ten points stretched along $y \approx x$ with a bit of spread. The first
principal component should point roughly at 45 degrees.""",
            "md",
        ),
        (
            r"""X = [
    [2.5, 2.4], [0.5, 0.7], [2.2, 2.9], [1.9, 2.2], [3.1, 3.0],
    [2.3, 2.7], [2.0, 1.6], [1.0, 1.1], [1.5, 1.6], [1.1, 0.9],
]
print(f"n = {len(X)} rows, d = {len(X[0])} features")""",
            "code",
        ),
        (
            r"""## 2. Standardise, then covary

PCA is scale sensitive: a feature measured in thousands would dominate a
feature measured in single digits. Standardising removes units, so covariance
below is really a correlation matrix.""",
            "md",
        ),
        (
            r"""from mlnotes import StandardScaler

scaled = StandardScaler().fit_transform(X)
print("first three standardised rows:", [[round(v, 3) for v in row] for row in scaled[:3]])


def covariance_matrix(rows):
    n = len(rows)
    width = len(rows[0])
    means = [sum(row[j] for row in rows) / n for j in range(width)]
    matrix = [[0.0] * width for _ in range(width)]
    for row in rows:
        centred = [row[j] - means[j] for j in range(width)]
        for i in range(width):
            for j in range(width):
                matrix[i][j] += centred[i] * centred[j] / (n - 1)
    return matrix


cov = covariance_matrix(scaled)
print("covariance matrix:")
for row in cov:
    print("  ", [round(value, 6) for value in row])""",
            "code",
        ),
        (
            r"""## 3. Power iteration

Multiplying any vector by the covariance matrix repeatedly amplifies the
dominant eigenvector, because the largest eigenvalue grows fastest. Normalising
after each step keeps the numbers usable, and the Rayleigh quotient recovers
the eigenvalue along the way.""",
            "md",
        ),
        (
            r"""def mat_vec(matrix, vector):
    return [sum(cell * value for cell, value in zip(row, vector)) for row in matrix]


def normalise(vector):
    length = sum(value * value for value in vector) ** 0.5
    return [value / length for value in vector]


def power_iteration(matrix, iterations=500, tolerance=1e-12):
    vector = normalise([1.0] * len(matrix))
    eigenvalue = 0.0
    for _ in range(iterations):
        product = mat_vec(matrix, vector)
        eigenvalue = sum(a * b for a, b in zip(vector, product))  # Rayleigh quotient
        updated = normalise(product)
        if max(abs(a - b) for a, b in zip(updated, vector)) < tolerance:
            vector = updated
            break
        vector = updated
    return eigenvalue, vector


first_value, first_vector = power_iteration(cov)
print(f"eigenvalue 1 = {first_value:.6f}")
print(f"eigenvector 1 = {[round(value, 6) for value in first_vector]}")""",
            "code",
        ),
        (
            r"""## 4. Deflation for the second component

Subtract $\lambda_1 v_1 v_1^T$ from the covariance matrix. The dominant
direction is now gone, so power iteration on the remainder returns the runner-up
component.""",
            "md",
        ),
        (
            r"""def deflate(matrix, eigenvalue, vector):
    return [
        [
            matrix[i][j] - eigenvalue * vector[i] * vector[j]
            for j in range(len(matrix))
        ]
        for i in range(len(matrix))
    ]


residual = deflate(cov, first_value, first_vector)
second_value, second_vector = power_iteration(residual)
total = sum(cov[i][i] for i in range(len(cov)))
print(f"eigenvalue 2 = {second_value:.6f}")
print(f"eigenvector 2 = {[round(value, 6) for value in second_vector]}")
print(f"explained variance ratio: {first_value / total:.4f}, {second_value / total:.4f}")
print(f"sum of eigenvalues vs trace: {first_value + second_value:.6f} vs {total:.6f}")""",
            "code",
        ),
        (
            r"""## 5. Project and reconstruct

Keeping one component means each row becomes a single number: its coordinate
along $v_1$. Multiplying back by $v_1$ gives the best rank-1 approximation, and
the leftover is the reconstruction error.""",
            "md",
        ),
        (
            r"""def project(rows, components):
    return [[sum(a * b for a, b in zip(row, component)) for component in components] for row in rows]


def reconstruct(projected, components):
    return [
        [sum(value * component[j] for value, component in zip(row, components)) for j in range(len(components[0]))]
        for row in projected
    ]


one_d = project(scaled, [first_vector])
rebuilt_one = reconstruct(one_d, [first_vector])
rebuilt_two = reconstruct(project(scaled, [first_vector, second_vector]), [first_vector, second_vector])


def mse(a, b):
    return sum((x - y) ** 2 for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b)) / (len(a) * len(a[0]))


print("compressed coordinates (PC1):", [round(row[0], 3) for row in one_d])
print(f"reconstruction MSE with 1 component: {mse(scaled, rebuilt_one):.6f}")
print(f"reconstruction MSE with 2 components: {mse(scaled, rebuilt_two):.6f}")""",
            "code",
        ),
        (
            r"""## 6. Seeing it

The projection is the shadow of the data on the main axis. (Plotting needs
matplotlib, listed in `requirements.txt`.)""",
            "md",
        ),
        (
            r"""# Plotting needs matplotlib (see requirements.txt).
import matplotlib.pyplot as plt

xs = [row[0] for row in scaled]
ys = [row[1] for row in scaled]
line_x = [-3.0, 3.0]
line_y = [value * (first_vector[1] / first_vector[0]) for value in line_x]

plt.scatter(xs, ys, label="standardised points")
plt.plot(line_x, line_y, color="tab:red", label="PC1")
plt.axhline(0.0, color="gray", linewidth=0.5)
plt.axvline(0.0, color="gray", linewidth=0.5)
plt.gca().set_aspect("equal")
plt.legend()
plt.title("First principal component")
plt.show()""",
            "code",
        ),
        (
            r"""## Exercises

1. Extend the deflation loop to three dimensions and check the eigenvalues sum
   to the trace.
2. Compare power iteration against the closed-form 2x2 eigenvalue formula and
   measure the iteration count needed for 1e-12 agreement.
3. Whiten the projection (divide each component by the square root of its
   eigenvalue) and confirm the new covariance is identity.
4. Apply this to the mixed-scale data from notebook 04 and explain why skipping
   standardisation gives a component that is basically the income feature.""",
            "md",
        ),
    ]


def nb09() -> list[tuple[str, str]]:
    return [
        (
            r"""# 09 · Model evaluation metrics

A single accuracy number hides almost everything interesting. This notebook
builds the confusion matrix, the precision/recall trade-off, ROC AUC and the
regression metrics, all by hand, then checks them against `mlnotes.metrics`.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Reading a confusion matrix without getting lost
- Why precision and recall pull in opposite directions
- Computing ROC AUC by ranking instead of plotting
- MSE / RMSE / MAE / R² and when each one lies to you
- Why the test set must never influence fitting decisions""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. A worked confusion matrix

Twelve predictions, two classes. Positive means "churned".""",
            "md",
        ),
        (
            r"""y_true = [1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
y_pred = [1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0]

tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 1)
fp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 1)
fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 1 and pred == 0)
tn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 0)
print(f"tp={tp} fp={fp} fn={fn} tn={tn}")

precision_by_hand = tp / (tp + fp)
recall_by_hand = tp / (tp + fn)
print(f"precision = {precision_by_hand:.4f}")
print(f"recall    = {recall_by_hand:.4f}")
print(f"f1        = {2 * precision_by_hand * recall_by_hand / (precision_by_hand + recall_by_hand):.4f}")""",
            "code",
        ),
        (
            r"""## 2. The same numbers from the library

`confusion_matrix` returns `matrix[actual][predicted]` with rows and columns in
sorted label order, so `matrix[1][1]` is `tp`.""",
            "md",
        ),
        (
            r"""from mlnotes import accuracy, confusion_matrix, f1, precision, recall

matrix = confusion_matrix(y_true, y_pred)
print("matrix[actual][predicted] =", matrix)
print(f"accuracy  = {accuracy(y_true, y_pred):.4f}")
print(f"precision = {precision(y_true, y_pred):.4f}")
print(f"recall    = {recall(y_true, y_pred):.4f}")
print(f"f1        = {f1(y_true, y_pred):.4f}")
assert matrix == [[tn, fp], [fn, tp]]""",
            "code",
        ),
        (
            r"""## 3. ROC AUC from ranks

Instead of drawing the ROC curve, count how often a random positive is scored
above a random negative. That probability *is* the AUC, and it can be computed
with a single sort:

$$\text{AUC} = \frac{\sum \text{rank}(positive) - \frac{n_+ (n_+ + 1)}{2}}{n_+ n_-}$$""",
            "md",
        ),
        (
            r"""from mlnotes import roc_auc

scores = [0.9, 0.4, 0.35, 0.8, 0.1, 0.65, 0.55, 0.2, 0.3, 0.15, 0.7, 0.05]
labels = y_true

pairs = sorted(zip(scores, labels))
rank_total = 0.0
positives = 0
for position, (score, label) in enumerate(pairs, start=1):
    if label == 1:
        rank_total += position
        positives += 1
negatives = len(pairs) - positives
manual_auc = (rank_total - positives * (positives + 1) / 2) / (positives * negatives)
print(f"rank sum of positives = {rank_total}")
print(f"manual AUC            = {manual_auc:.6f}")
print(f"mlnotes.roc_auc       = {roc_auc(labels, scores):.6f}")""",
            "code",
        ),
        (
            r"""## 4. Threshold sweep

Push the threshold up and precision rises while recall falls. There is no
threshold that improves both; pick one from the cost of each error type.""",
            "md",
        ),
        (
            r"""print(f"{'threshold':>9} {'precision':>9} {'recall':>7} {'f1':>7}")
for threshold in (0.1, 0.3, 0.5, 0.6, 0.7, 0.9):
    guessed = [1 if score >= threshold else 0 for score in scores]
    print(
        f"{threshold:>9.2f} {precision(labels, guessed):>9.4f} "
        f"{recall(labels, guessed):>7.4f} {f1(labels, guessed):>7.4f}"
    )""",
            "code",
        ),
        (
            r"""## 5. Regression metrics

MSE punishes big misses (it squares), MAE is in the original units, RMSE is
also in the original units but still weights large errors heavily, and R² is
relative to "always predict the mean".""",
            "md",
        ),
        (
            r"""from mlnotes import mae, mse, r2, rmse

truth = [3.0, -0.5, 2.0, 7.0]
guess = [2.5, 0.0, 2.0, 8.0]
print(f"MSE  = {mse(truth, guess):.6f}")
print(f"RMSE = {rmse(truth, guess):.6f}")
print(f"MAE  = {mae(truth, guess):.6f}")
print(f"R2   = {r2(truth, guess):.6f}")

# A single wild miss hurts MSE far more than MAE.
outlier_truth = [1.0, 2.0, 3.0, 100.0]
outlier_guess = [1.0, 2.0, 3.0, 4.0]
print(f"outlier MSE={mse(outlier_truth, outlier_guess):.1f} MAE={mae(outlier_truth, outlier_guess):.1f}")""",
            "code",
        ),
        (
            r"""## 6. Split discipline

Measuring on training rows rewards memorisation. Splitting first and only
looking at the test rows costs one line and gives an honest estimate.""",
            "md",
        ),
        (
            r"""from mlnotes import DecisionTreeClassifier, train_test_split

X = [[float(index)] for index in range(20)]
y = ["even" if index % 2 == 0 else "odd" for index in range(20)]

train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.25, random_state=17)
model = DecisionTreeClassifier().fit(train_X, train_y)
print(f"train accuracy = {model.score(train_X, train_y):.4f}")
print(f"test  accuracy = {model.score(test_X, test_y):.4f}  # the only number that counts")""",
            "code",
        ),
        (
            r"""## 7. Optional: one table for everything

If pandas is installed (`requirements.txt`) this cell prints every metric for
the same predictions.""",
            "md",
        ),
        (
            r"""# Needs pandas (see requirements.txt).
import pandas as pd

summary = pd.DataFrame(
    {
        "metric": ["accuracy", "precision", "recall", "f1"],
        "value": [
            accuracy(y_true, y_pred),
            precision(y_true, y_pred),
            recall(y_true, y_pred),
            f1(y_true, y_pred),
        ],
    }
)
print(summary.to_string(index=False))""",
            "code",
        ),
        (
            r"""## Exercises

1. Build a multi-class confusion matrix for three labels and compute macro
   precision by hand.
2. Add a tolerance-based accuracy for regression (`|error| < 0.5`) and discuss
   why it is rarely reported.
3. Recompute AUC with tied scores in two places and confirm the tie handling
   matches `roc_auc`.
4. Repeat section 6 fifty times with different seeds and report the mean and
   spread of the test accuracy.""",
            "md",
        ),
    ]


def nb10() -> list[tuple[str, str]]:
    return [
        (
            r"""# 10 · Feature engineering

Models are only as good as their inputs. This notebook turns a messy little
table -- mixed scales, categories, missing values -- into a numeric matrix, and
shows the one mistake that silently inflates every score: fitting a scaler on
the full dataset.""",
            "md",
        ),
        (
            r"""## What you'll learn

- Standardising and min-max scaling, and when to prefer each
- One-hot encoding with a stable column order
- Mean imputation for gaps
- Binning and interaction features
- Data leakage: why preprocessing belongs inside the split""",
            "md",
        ),
        (BOOTSTRAP, "code"),
        (
            r"""## 1. The raw table

Three features: age (years), income (dollars) and city (a category). One income
is missing.""",
            "md",
        ),
        (
            r"""rows = [
    [22.0, 42000.0, "almaty"],
    [35.0, 78000.0, "astana"],
    [41.0, 121000.0, "almaty"],
    [29.0, None, "shymkent"],
    [52.0, 154000.0, "astana"],
    [47.0, 96000.0, "shymkent"],
]
print(f"{'age':>4} {'income':>9} {'city':<9}")
for age, income, city in rows:
    print(f"{age:>4.0f} {('missing' if income is None else f'{income:>9,.0f}')} {city:<9}")""",
            "code",
        ),
        (
            r"""## 2. Impute first

Mean imputation is crude but honest: it keeps the row and preserves the column
mean. Any statistic that would be computed on the test set is leakage, so the
mean must come from training rows only.""",
            "md",
        ),
        (
            r"""from mlnotes import impute_mean

numeric = [[age, income] for age, income, _ in rows]
filled = impute_mean(numeric)
print("imputed income column:", [row[1] for row in filled])
mean_income = sum(row[1] for row in filled) / len(filled)
print(f"column mean after imputation: {mean_income:,.2f}")""",
            "code",
        ),
        (
            r"""## 3. Scale

Standardisation gives mean 0, standard deviation 1 and is the default for
anything distance based (KNN, k-means, PCA). Min-max keeps the shape and maps to
a fixed interval, which is handy for bounded inputs but very sensitive to a
single outlier.""",
            "md",
        ),
        (
            r"""from mlnotes import MinMaxScaler, StandardScaler

standard = StandardScaler().fit_transform(filled)
minmax = MinMaxScaler().fit_transform(filled)

print(f"{'age z':>8} {'income z':>9} {'age 0-1':>8} {'income 0-1':>11}")
for z_row, m_row in zip(standard, minmax):
    print(f"{z_row[0]:>8.3f} {z_row[1]:>9.3f} {m_row[0]:>8.3f} {m_row[1]:>11.3f}")""",
            "code",
        ),
        (
            r"""## 4. Encode categories

One-hot encoding turns a categorical column into indicator columns. Fixing the
category order matters: model coefficients are positional, so reordering the
columns reshuffles the weights.""",
            "md",
        ),
        (
            r"""from mlnotes import one_hot

cities = [city for _, _, city in rows]
encoded, categories = one_hot(cities)
print("categories:", categories)
print("encoded rows:", encoded)

# A fixed vocabulary keeps column meaning stable for future rows.
new_row_encoded, _ = one_hot(["astana"], categories=categories)
print("new row encoded:", new_row_encoded)""",
            "code",
        ),
        (
            r"""## 5. Binning and interaction features

Binning smooths noisy numeric features into ordered buckets; interactions let a
linear model represent "young *and* high income". Both are cheap to compute and
easy to explain.""",
            "md",
        ),
        (
            r"""def bin_age(age, edges=(25.0, 40.0, 55.0)):
    for index, edge in enumerate(edges):
        if age < edge:
            return f"bucket_{index}"
    return f"bucket_{len(edges)}"


def ratio(income, age):
    return income / age


print(f"{'age':>4} {'bucket':<10} {'income/age':>12}")
for age, income in filled:
    print(f"{age:>4.0f} {bin_age(age):<10} {ratio(income, age):>12,.2f}")""",
            "code",
        ),
        (
            r"""## 6. Put it together

A hand-written transformer keeps the order of operations explicit. Standardise
the numeric block, one-hot the categorical block, concatenate.""",
            "md",
        ),
        (
            r"""def build_features(rows, scaler=None, categories=None):
    numeric = impute_mean([[age, income] for age, income, _ in rows])
    scaler = scaler or StandardScaler().fit(numeric)
    encoded, categories = one_hot([city for _, _, city in rows], categories)
    scaled = scaler.transform(numeric)
    return [z_row + flags for z_row, flags in zip(scaled, encoded)], scaler, categories


features, scaler, categories = build_features(rows)
print(f"design matrix: {len(features)} rows x {len(features[0])} columns")
for row in features:
    print("  ", [round(value, 3) for value in row])""",
            "code",
        ),
        (
            r"""## 7. The leakage trap

Watch what happens when the scaler is fitted before the split: the training
matrix suddenly knows the test rows' mean. The effect is small here, but on
small datasets it can be the difference between a believable score and a
fantasy.""",
            "md",
        ),
        (
            r"""from mlnotes import train_test_split

# Wrong: fit on every row, including the ones you will test on.
leaky_scaler = StandardScaler().fit(impute_mean([[a, i] for a, i, _ in rows]))
# Right: fit on the training rows only, then transform the test rows.
clean_scaler = StandardScaler().fit(impute_mean([[a, i] for a, i, _ in rows[:4]]))
print(f"leaky mean income (scaled units): {leaky_scaler.mean_[1]:,.2f}")
print(f"clean mean income (scaled units): {clean_scaler.mean_[1]:,.2f}")

X_train, X_test, _, _ = train_test_split([[a, i or 0.0] for a, i, _ in rows], [0] * 6, test_size=0.34, random_state=3)
print(f"split sizes: train={len(X_train)} test={len(X_test)}")""",
            "code",
        ),
        (
            r"""## Exercises

1. Replace mean imputation with median imputation and explain which feature
   benefits.
2. Add a "has_missing_income" indicator column and argue for or against it.
3. Implement target encoding for `city` using training-fold means only.
4. Build the same feature matrix in a function that takes a raw row and returns
   the transformed vector, then verify it matches `build_features` row by row.""",
            "md",
        ),
    ]


REGISTRY = [
    ("01_linear_regression_from_scratch", nb01),
    ("02_gradient_descent", nb02),
    ("03_logistic_regression", nb03),
    ("04_knn", nb04),
    ("05_decision_tree", nb05),
    ("06_random_forest", nb06),
    ("07_kmeans_clustering", nb07),
    ("08_pca_dimensionality_reduction", nb08),
    ("09_model_evaluation_metrics", nb09),
    ("10_feature_engineering", nb10),
]


def write_notebook(name: str, builder) -> Path:
    """Serialise one notebook and return its path."""
    prefix = name.split("_")[0]
    cells = builder()
    document = build(cells, prefix=prefix)
    path = NOTEBOOK_DIR / f"{name}.ipynb"
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main() -> int:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    total_cells = 0
    for name, builder in REGISTRY:
        path = write_notebook(name, builder)
        document = json.loads(path.read_text(encoding="utf-8"))
        code_cells = sum(1 for cell in document["cells"] if cell["cell_type"] == "code")
        total_cells += len(document["cells"])
        print(f"{path.name}: {len(document['cells'])} cells ({code_cells} code)")
    print(f"\n{len(REGISTRY)} notebooks, {total_cells} cells total -> {NOTEBOOK_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
