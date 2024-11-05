"""Run ``python -m mlnotes`` for a one-screen tour of every estimator.

The numbers printed here come from tiny, fixed datasets so the output is
stable between runs; the unittest suite asserts the same values.
"""

from __future__ import annotations

from .cluster import KMeans
from .linear import LinearRegression
from .logistic import LogisticRegression
from .metrics import accuracy, confusion_matrix, f1, roc_auc
from .preprocess import StandardScaler, train_test_split
from .tree import DecisionTreeClassifier


def _section(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def _linear_demo() -> None:
    _section("Linear regression")
    X = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
    y = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]
    normal = LinearRegression().fit(X, y)
    gd = LinearRegression(method="gd", learning_rate=0.02, n_iters=5000).fit(X, y)
    print(f"normal equation : y = {normal.coef_[0]:.3f}x + {normal.intercept_:.3f}")
    print(f"gradient descent: y = {gd.coef_[0]:.3f}x + {gd.intercept_:.3f} "
          f"({gd.n_iter_} steps)")
    print(f"train R2        : normal={normal.score(X, y):.6f}  gd={gd.score(X, y):.6f}")


def _logistic_demo() -> None:
    _section("Logistic regression")
    X = [[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [5.0]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LogisticRegression(learning_rate=0.5, n_iters=2000).fit(Xs, y)
    probabilities = model.predict_proba(Xs)
    print("probabilities   : " + " ".join(f"{p:.3f}" for p in probabilities))
    print(f"accuracy        : {model.score(Xs, y):.4f}")
    print(f"roc_auc         : {roc_auc(y, probabilities):.4f}")


def _metrics_demo() -> None:
    _section("Metrics")
    y_true = [1, 0, 1, 1, 0, 1, 0, 0]
    y_pred = [1, 0, 1, 0, 0, 1, 1, 0]
    print(f"confusion_matrix: {confusion_matrix(y_true, y_pred)}")
    print(f"accuracy        : {accuracy(y_true, y_pred):.4f}")
    print(f"f1              : {f1(y_true, y_pred):.4f}")


def _tree_demo() -> None:
    _section("Decision tree")
    # "Play tennis" style data: outlook splits first, then wind finishes the job
    # for the sunny and rainy branches.
    X = [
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
    y = ["yes", "no", "yes", "yes", "yes", "yes", "no", "yes", "no", "yes"]
    tree = DecisionTreeClassifier(max_depth=3, criterion="entropy").fit(X, y)
    print(f"depth / leaves  : {tree.depth} / {tree.n_leaves}")
    print(f"train accuracy  : {tree.score(X, y):.4f}")
    print("feature weights : " + ", ".join(f"{w:.3f}" for w in tree.feature_importances_))


def _cluster_demo() -> None:
    _section("k-means clustering")
    X = [
        [0.0, 0.0], [0.5, 0.2], [0.2, 0.4],
        [5.0, 5.0], [5.4, 4.8], [4.7, 5.2],
        [10.0, 1.0], [10.3, 0.7], [9.6, 1.4],
    ]
    model = KMeans(n_clusters=3, random_state=7).fit(X)
    print(f"inertia         : {model.inertia_:.6f}")
    print(f"labels          : {model.labels_}")
    print(f"n_iter          : {model.n_iter_}")


def main() -> int:
    print(f"mlnotes tour -- standard library only")
    _linear_demo()
    _logistic_demo()
    _metrics_demo()
    _tree_demo()
    _cluster_demo()
    _section("Split preview")
    X_train, X_test, y_train, y_test = train_test_split(
        [[i] for i in range(10)], list(range(10)), test_size=0.3, random_state=42
    )
    print(f"train rows      : {len(X_train)} -> {y_train}")
    print(f"test rows       : {len(X_test)} -> {y_test}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
