"""mlnotes -- machine learning from scratch, standard library only.

Every estimator works on plain Python lists so you can read the maths without
a tensor library in the way.  ``requirements.txt`` lists the notebook tooling
(numpy/pandas/matplotlib/jupyter); importing this package needs none of it.

Quick example::

    from mlnotes import LinearRegression, train_test_split
    X = [[0.0], [1.0], [2.0], [3.0]]
    y = [1.0, 3.0, 5.0, 7.0]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    print(round(model.score(X_test, y_test), 4))
"""

from __future__ import annotations

from .cluster import KMeans, elbow, kmeans_plus_plus, squared_distance
from .linear import LinearRegression, solve_linear_system
from .logistic import LogisticRegression, log_loss, sigmoid
from .metrics import (
    accuracy,
    confusion_matrix,
    f1,
    mae,
    mse,
    precision,
    r2,
    r2_score,
    recall,
    rmse,
    roc_auc,
)
from .preprocess import MinMaxScaler, StandardScaler, impute_mean, one_hot, train_test_split
from .tree import DecisionTreeClassifier, entropy, gini, information_gain

__version__ = "0.2.0"

__all__ = [
    "DecisionTreeClassifier",
    "KMeans",
    "LinearRegression",
    "LogisticRegression",
    "MinMaxScaler",
    "StandardScaler",
    "accuracy",
    "confusion_matrix",
    "elbow",
    "entropy",
    "f1",
    "gini",
    "impute_mean",
    "information_gain",
    "kmeans_plus_plus",
    "log_loss",
    "mae",
    "mse",
    "one_hot",
    "precision",
    "r2",
    "r2_score",
    "recall",
    "rmse",
    "roc_auc",
    "sigmoid",
    "solve_linear_system",
    "squared_distance",
    "train_test_split",
    "__version__",
]
