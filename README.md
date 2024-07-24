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

