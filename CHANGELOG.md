# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned

- Binary threshold splits for `DecisionTreeClassifier` so continuous features
  no longer need to be pre-binned.
- `k_fold` and `stratified_k_fold` helpers in `mlnotes.preprocess`.
- A `PCA` estimator with `fit`, `transform` and `explained_variance_ratio_`.

## [0.2.0] - 2026-11-30

### Added

- `mlnotes.logistic.LogisticRegression` with `decision_function`,
  `predict_proba`, per-call thresholds, L2 penalty and loss history.
- `mlnotes.tree.DecisionTreeClassifier`: multiway ID3-style splits, gini or
  entropy, `max_depth`, `min_samples_split`, `min_samples_leaf`,
  `feature_importances_` and `export_text`.
- `mlnotes.cluster.KMeans` with k-means++ seeding, `n_init` restarts, inertia,
  empty-cluster recovery and the `elbow` helper.
- Ten notebooks covering regression, gradient descent, classification, trees,
  forests, clustering, PCA, metrics and feature engineering.
- `python -m mlnotes` tour that prints a reproducible summary of every
  estimator.
- `tools/make_notebooks.py`, a deterministic notebook generator.
- Tests for notebook structure: nbformat 4, sequential execution counts, cell
  ids and compilable code cells.

### Changed

- `train_test_split` now takes the test rows from the leading slice, matching
  scikit-learn's convention when `shuffle=False`.
- Binary metrics require the positive label to appear in the data or to be
  declared through `labels=[...]`, instead of silently scoring zero.
- `LinearRegression.score` has an explicit `r2` alias for readability in
  result tables.

### Fixed

- `LogisticRegression.decision_function` included the intercept in the weight
  vector while iterating raw rows, which dropped the coefficient from every
  score.
- The decision tree paired a filtered label list with the unfiltered feature
  mask, producing empty child nodes on multiway splits.

## [0.1.0] - 2026-11-12

### Added

- `LinearRegression` with the normal equation (Gaussian elimination with
  partial pivoting) and batch gradient descent.
- `mlnotes.metrics`: accuracy, precision, recall, F1, confusion matrix, ROC AUC,
  MSE, RMSE, MAE and R².
- `mlnotes.preprocess`: `StandardScaler`, `MinMaxScaler`, seeded
  `train_test_split`, `one_hot` and `impute_mean`.
- The first four notebooks and the unittest suite.
