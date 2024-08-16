# ml-notes

Machine-learning notes you can read end to end: ten notebooks and a small pure-Python library, no numpy required.

[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![dependencies](https://img.shields.io/badge/runtime_deps-none-brightgreen)](requirements.txt)
[![tests](https://img.shields.io/badge/tests-116%20passing-brightgreen)](tests)
[![notebooks](https://img.shields.io/badge/notebooks-10-orange)](notebooks)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

The point of this repository is to have every algorithm written out in plain
Python lists, so the maths is visible and nothing hides behind a compiled
kernel. The notebooks explain the ideas; `src/mlnotes` collects the same code
into small, tested classes you can import.

## Table of contents

- [Notebooks](#notebooks)
  - [01 · Linear regression from scratch](notebooks/01_linear_regression_from_scratch.ipynb)
  - [02 · Gradient descent](notebooks/02_gradient_descent.ipynb)
  - [03 · Logistic regression](notebooks/03_logistic_regression.ipynb)
  - [04 · k-nearest neighbours](notebooks/04_knn.ipynb)
  - [05 · Decision trees](notebooks/05_decision_tree.ipynb)
  - [06 · Random forests](notebooks/06_random_forest.ipynb)
  - [07 · k-means clustering](notebooks/07_kmeans_clustering.ipynb)
  - [08 · PCA and dimensionality reduction](notebooks/08_pca_dimensionality_reduction.ipynb)
  - [09 · Model evaluation metrics](notebooks/09_model_evaluation_metrics.ipynb)
  - [10 · Feature engineering](notebooks/10_feature_engineering.ipynb)
- [Library modules](#library-modules)
- [Results](#results)
- [Install](#install)
- [Usage](#usage)
- [Running the notebooks](#running-the-notebooks)
- [Project structure](#project-structure)
- [Testing](#testing)
- [What's next](#whats-next)
- [License](#license)

## Notebooks

Each notebook is a self-contained lesson: motivation, the maths, runnable
cells, hand-checked numbers, and four exercises that push past what the cells
show.

| # | Notebook | What it covers | Code cells |
|---|----------|---------------|-----------:|
| 01 | [Linear regression from scratch](notebooks/01_linear_regression_from_scratch.ipynb) | The one-feature closed form, the normal equation via $X^TX$, residuals, a collinear matrix that refuses to fit | 7 |
| 02 | [Gradient descent](notebooks/02_gradient_descent.ipynb) | The update rule, learning-rate sweeps (including divergence), why scaling stabilises training, stopping rules and loss curves | 7 |
| 03 | [Logistic regression](notebooks/03_logistic_regression.ipynb) | Sigmoid, log loss, fitting on two features, sweeping the decision threshold, L2 regularisation, class imbalance | 7 |
| 04 | [k-nearest neighbours](notebooks/04_knn.ipynb) | Distance functions, a from-scratch KNN with weighted voting, why unscaled features destroy it, choosing `k` with leave-one-out | 6 |
| 05 | [Decision trees](notebooks/05_decision_tree.ipynb) | Gini and entropy by hand, information-gain ranking, growing and printing a tree, depth sweeps, the greedy XOR trap | 6 |
| 06 | [Random forests](notebooks/06_random_forest.ipynb) | Bootstrap sampling, feature subsampling, a forest built on the library tree, out-of-bag accuracy, variance across seeds | 6 |
| 07 | [k-means clustering](notebooks/07_kmeans_clustering.ipynb) | Lloyd's algorithm step by step, k-means++ seeding, inertia, elbow plots and its failure modes | 6 |
| 08 | [PCA](notebooks/08_pca_dimensionality_reduction.ipynb) | Covariance matrices, power iteration, deflation, explained variance ratio, projection and reconstruction error | 7 |
| 09 | [Model evaluation metrics](notebooks/09_model_evaluation_metrics.ipynb) | Confusion matrices, precision/recall/F1, ROC AUC by ranks, regression metrics, split discipline | 8 |
| 10 | [Feature engineering](notebooks/10_feature_engineering.ipynb) | Imputation, standardisation vs min-max, one-hot encoding, binning, interactions and the leakage trap | 8 |

All 64 non-plotting code cells execute cleanly on the standard library; the four
optional cells that draw a figure or print a pandas table need the packages in
`requirements.txt`.

## Library modules

| Module | Contents |
|--------|----------|
| `mlnotes.linear` | `LinearRegression` (normal equation or batch gradient descent), `solve_linear_system` |
| `mlnotes.logistic` | `LogisticRegression` with `predict_proba`, thresholding, L2 penalty, `sigmoid`, `log_loss` |
| `mlnotes.metrics` | `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`, `roc_auc`, `mse`, `rmse`, `mae`, `r2` |
| `mlnotes.preprocess` | `StandardScaler`, `MinMaxScaler`, seeded `train_test_split`, `one_hot`, `impute_mean` |
| `mlnotes.tree` | `DecisionTreeClassifier` (multiway ID3-style, gini or entropy, depth and leaf limits), `gini`, `entropy`, `information_gain` |
| `mlnotes.cluster` | `KMeans` with k-means++ and `n_init` restarts, `elbow`, `kmeans_plus_plus`, `squared_distance` |

Every estimator returns and accepts plain `list[list[float]]` matrices. Nothing
in `src/` imports a third-party package.

## Results

These are not illustrative numbers: each row is asserted by a unit test in
`tests/`, so a regression in the maths fails the suite.

| Experiment | Setup | Result | Test |
|------------|-------|--------|------|
| Linear regression, normal equation | `y = 2x + 1`, six points | `coef=2.000000`, `intercept=1.000000`, `R²=1.000000` | `test_normal_equation_recovers_exact_line` |
| Linear regression, gradient descent | same data, `alpha=0.02` | `coef=2.000004`, `intercept=0.999981`, stops at 1394 steps | `test_gradient_descent_matches_normal_equation` |
| Linear regression on noisy data | four points, best fit `y = 1.6x - 0.5` | `R²=0.984615384615` | `test_noisy_fit_reports_reference_r2` |
| Logistic regression | 8 rows, separable after scaling | accuracy `1.0000`, ROC AUC `1.0000`, final log loss `0.007427` | `test_separable_data_is_classified_perfectly` |
| Decision tree | play-tennis, `criterion="entropy"` | depth `2`, leaves `4`, train accuracy `1.000`, importances `[0.5509, 0.4491]` | `test_learns_the_training_data` |
| k-means | nine points, three blobs, `random_state=7` | inertia `29/30 = 0.966667`, labels `[2,2,2,0,0,0,1,1,1]`, 2 iterations | `test_inertia_matches_reference_value` |
| Elbow | same blobs, `k=1..4` | `188.562222`, `70.09`, `0.966667`, `0.658333` | `test_elbow_returns_decreasing_inertia` |
| Metrics | `y_true=[3,-0.5,2,7]`, `y_pred=[2.5,0,2,8]` | MSE `0.375`, RMSE `0.612372436`, MAE `0.5`, R² `0.948608137045` | `test_mse_rmse_mae`, `test_r2_reference_value` |
| ROC AUC | `y=[0,0,1,1]`, scores `[0.1,0.4,0.35,0.8]` | `0.75` | `test_roc_auc_known_imperfect_ranking` |
| Standard scaler | `[[1,2],[3,4],[5,6]]` | mean `[3.0, 4.0]`, std `1.632993162` | `test_learned_statistics` |

## Install

No installation is required to use the library -- it is plain Python 3.10+ and
the standard library is the only dependency. Clone and put `src/` on the path:

```bash
git clone https://github.com/ShonjoyAZ/ml-notes.git
cd ml-notes
export PYTHONPATH="$PWD/src"
python3 -c "import mlnotes; print(mlnotes.__version__)"
```

```
0.2.0
```

The notebooks additionally need the packages listed in `requirements.txt`
(numpy, pandas, matplotlib, jupyter). They are optional: only four cells across
the ten notebooks use matplotlib or pandas.

## Usage

A guided tour of every estimator, printed from fixed data so the output is
stable:

```bash
cd ml-notes
PYTHONPATH=src python3 -m mlnotes
```

```
mlnotes tour -- standard library only

Linear regression
-----------------
normal equation : y = 2.000x + 1.000
gradient descent: y = 2.000x + 1.000 (1394 steps)
train R2        : normal=1.000000  gd=1.000000

Logistic regression
-------------------
probabilities   : 0.000 0.000 0.001 0.028 0.971 0.999 1.000 1.000
accuracy        : 1.0000
roc_auc         : 1.0000

Metrics
-------
confusion_matrix: [[3, 1], [1, 3]]
accuracy        : 0.7500
f1              : 0.7500

Decision tree
-------------
depth / leaves  : 2 / 4
train accuracy  : 1.0000
feature weights : 0.551, 0.449

k-means clustering
------------------
inertia         : 1.026667
labels          : [2, 2, 2, 0, 0, 0, 1, 1, 1]
n_iter          : 2

Split preview
-------------
train rows      : 7 -> [8, 5, 6, 9, 4, 0, 1]
test rows       : 3 -> [7, 3, 2]
```

Fitting a model in your own script:

```python
from mlnotes import LinearRegression, train_test_split
from mlnotes.metrics import rmse

X = [[hours] for hours in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)]
y = [52.0, 55.0, 61.0, 65.0, 68.0, 74.0]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.34, random_state=42)
model = LinearRegression().fit(X_train, y_train)
print(f"fit: score = {model.intercept_:.2f} + {model.coef_[0]:.2f} * hours")
print(f"held-out RMSE: {rmse(y_test, model.predict(X_test)):.3f}")
```

```
fit: score = 47.52 + 4.29 * hours
held-out RMSE: 0.751
```

Classifying with a probability threshold:

```python
from mlnotes import LogisticRegression, StandardScaler

X = [[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [5.0]]
y = [0, 0, 0, 0, 1, 1, 1, 1]

scaler = StandardScaler()
model = LogisticRegression(learning_rate=0.5, n_iters=2000).fit(scaler.fit_transform(X), y)
print([round(p, 3) for p in model.predict_proba(scaler.transform(X))])
print(model.predict(scaler.transform(X)))
```

```
[0.0, 0.0, 0.001, 0.028, 0.971, 0.999, 1.0, 1.0]
[0, 0, 0, 0, 1, 1, 1, 1]
```

## Running the notebooks

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/
```

Or render one notebook without a browser:

```bash
jupyter nbconvert --to notebook --execute notebooks/05_decision_tree.ipynb
```

The notebooks locate the library themselves, so they work whether Jupyter was
started in the repository root or in `notebooks/`. Regenerate the `.ipynb` files
after editing their sources:

```bash
python3 tools/make_notebooks.py
```

```
01_linear_regression_from_scratch.ipynb: 17 cells (7 code)
02_gradient_descent.ipynb: 16 cells (7 code)
...
10 notebooks, 157 cells total -> /path/to/ml-notes/notebooks
```

## Project structure

```
ml-notes/
├── notebooks/                  # ten teaching notebooks (nbformat 4.5)
│   ├── 01_linear_regression_from_scratch.ipynb
│   ├── 02_gradient_descent.ipynb
│   ├── 03_logistic_regression.ipynb
│   ├── 04_knn.ipynb
│   ├── 05_decision_tree.ipynb
│   ├── 06_random_forest.ipynb
│   ├── 07_kmeans_clustering.ipynb
│   ├── 08_pca_dimensionality_reduction.ipynb
│   ├── 09_model_evaluation_metrics.ipynb
│   └── 10_feature_engineering.ipynb
├── src/
│   └── mlnotes/
│       ├── __init__.py         # public API and version
│       ├── __main__.py         # `python -m mlnotes` tour
│       ├── linear.py           # normal equation + gradient descent
│       ├── logistic.py         # sigmoid, log loss, thresholding
│       ├── metrics.py          # classification and regression metrics
│       ├── preprocess.py       # scalers, split, one-hot, imputation
│       ├── tree.py             # ID3-style decision tree
│       └── cluster.py          # k-means++ and elbow helper
├── tests/                      # 116 unittest cases
│   ├── __init__.py
│   ├── test_cluster.py
│   ├── test_linear.py
│   ├── test_logistic.py
│   ├── test_metrics.py
│   ├── test_notebooks.py
│   ├── test_preprocess.py
│   └── test_tree.py
├── tools/
│   └── make_notebooks.py       # deterministic notebook generator
├── CHANGELOG.md
├── LICENSE
├── README.md
└── requirements.txt
```

## Testing

```bash
python3 -m unittest discover -s tests -t .
```

```
....................................................................................................................
----------------------------------------------------------------------
Ran 116 tests in 0.121s

OK
```

`tests/test_notebooks.py` also validates every notebook: nbformat 4 structure,
sequential `execution_count`, cell ids, non-empty sources, and that all code
cells compile.

## What's next

- Binary threshold splits for the decision tree, so continuous features stop
  being treated as categories (and XOR data fits at depth two).
- Cross-validation helpers (`k_fold`, `stratified_k_fold`) instead of the
  hand-rolled leave-one-out loop in notebook 04.
- Multinomial logistic regression with softmax and a proper one-vs-rest
  comparison.
- PCA as an estimator class (`fit`, `transform`, `explained_variance_ratio_`)
  built on the power-iteration code from notebook 08.
- Visualisations committed as images so the notebooks render on GitHub without
  executing them.

## License

Released under the MIT License. See [LICENSE](LICENSE) for the full text.

Copyright (c) 2026 Shonjoy
