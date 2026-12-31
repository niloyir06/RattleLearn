"""The data sets of scikit-learn, from end to end: with holes, through pipelines, and scored on folds that were held out.

Models that have one right answer have to score what scikit-learn's do, fold by fold. Forests and boosting make other random
choices, so there the mean scores have to be close, and neither may be the worse one by much.
"""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.model_selection import KFold, PredefinedSplit, StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from harness import counts, matrix, of_word, run, vector
from test_selection import labels_of, request

BEFORE = {
    "plain": lambda: [],
    "standard": lambda: [StandardScaler()],
    "ranged": lambda: [MinMaxScaler((-1, 2))],
    "gaps": lambda: [],
    "median-standard": lambda: [SimpleImputer(strategy="median"), StandardScaler()],
    "squares-standard": lambda: [PolynomialFeatures(2, include_bias=False), StandardScaler()],
    "standard-principal": lambda: [StandardScaler(), PCA(3)],
}
WHOLE = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


def classes(name, holes=0.0):
    rows, labels = WHOLE[name](return_X_y=True)
    rows = rows.astype(float)
    if holes:
        rows[np.random.default_rng(0).random(rows.shape) < holes] = np.nan
    folds = labels_of(StratifiedKFold(5, shuffle=True, random_state=1).split(rows, labels), len(rows))
    return rows, labels, np.array(folds)


def diabetes(holes=0.0):
    rows, targets = load_diabetes(return_X_y=True)
    rows = rows.copy()
    if holes:
        rows[np.random.default_rng(0).random(rows.shape) < holes] = np.nan
    return rows, targets, np.array(labels_of(KFold(5, shuffle=True, random_state=1).split(rows), len(rows)))


def study(before, name, whole, others, rows, folds, labels=(), targets=()):
    """The score of each fold, and what a model of all rows answers for each."""
    line = run([request(before, name, whole, others, rows.shape[1], 5, folds, rows, rows, labels, targets)])[0]
    words = line.split()
    return np.array([of_word(word) for word in words[:5]]), words[5:]


def theirs(before, model, rows, aims, folds, scoring):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = make_pipeline(*BEFORE[before](), model)
        return cross_val_score(pipe, rows, aims, cv=PredefinedSplit(folds), scoring=scoring), pipe.fit(rows, aims).predict(rows)


EXACT = [
    ("iris", "standard", "neighbors", lambda k: [k, 5, 1], [], lambda: KNeighborsClassifier(5)),
    ("wine", "ranged", "neighbors", lambda k: [k, 7, 4], [], lambda: KNeighborsClassifier(7)),
    ("digits", "plain", "neighbors", lambda k: [k, 3, 4], [], lambda: KNeighborsClassifier(3)),
    ("wine", "ranged", "neighbors-close", lambda k: [k, 7, 2], [], lambda: KNeighborsClassifier(7, weights="distance")),
    ("digits", "standard-principal", "neighbors", lambda k: [k, 9, 4], [], lambda: KNeighborsClassifier(9)),
    ("iris", "plain", "bayes", lambda k: [k], [1e-9], GaussianNB),
    ("wine", "standard-principal", "bayes", lambda k: [k], [1e-9], GaussianNB),
    ("cancer", "median-standard", "bayes", lambda k: [k], [1e-9], GaussianNB),
    ("cancer", "standard", "logistic", lambda k: [100], [1.0, 1e-10], lambda: LogisticRegression(C=1.0, tol=1e-10, max_iter=5000)),
    ("cancer", "median-standard", "logistic", lambda k: [100], [0.1, 1e-10], lambda: LogisticRegression(C=0.1, tol=1e-10, max_iter=5000)),
    ("iris", "squares-standard", "multinomial", lambda k: [100, k, 1], [1.0, 1e-9], lambda: LogisticRegression(C=1.0, tol=1e-10, max_iter=5000)),
    ("wine", "median-standard", "multinomial", lambda k: [100, k, 3], [1.0, 1e-9], lambda: LogisticRegression(C=1.0, tol=1e-10, max_iter=5000)),
    ("digits", "ranged", "multinomial", lambda k: [100, k, 4], [0.1, 1e-9], lambda: LogisticRegression(C=0.1, tol=1e-10, max_iter=5000)),
    ("iris", "squares-standard", "one_vs_rest", lambda k: [100, k, 1], [1.0, 1e-10], lambda: OneVsRestClassifier(LogisticRegression(C=1.0, tol=1e-10, max_iter=5000))),
    ("wine", "median-standard", "one_vs_rest", lambda k: [100, k, 3], [1.0, 1e-10], lambda: OneVsRestClassifier(LogisticRegression(C=1.0, tol=1e-10, max_iter=5000))),
    ("digits", "ranged", "one_vs_rest", lambda k: [100, k, 4], [0.1, 1e-10], lambda: OneVsRestClassifier(LogisticRegression(C=0.1, tol=1e-10, max_iter=5000))),
]


@pytest.mark.parametrize("data,before,name,whole,others,model", EXACT, ids=[f"{one[0]}-{one[1]}-{one[2]}" for one in EXACT])
def test_classifiers_with_one_answer(data, before, name, whole, others, model):
    rows, labels, folds = classes(data, holes=0.1 if before.startswith("median") else 0.0)
    ours, answers = study(before, name, whole(int(labels.max()) + 1), others, rows, folds, labels=labels)
    scores, expected = theirs(before, model(), rows, labels, folds, "accuracy")
    np.testing.assert_array_equal(ours, scores)
    np.testing.assert_array_equal([int(word) for word in answers], expected)


NUMBERS = [
    ("standard", "ridge", [1], [1.0, 1e-10], lambda: Ridge(1.0)),
    ("median-standard", "ridge", [4], [10.0, 1e-10], lambda: Ridge(10.0)),
    ("squares-standard", "ridge", [1], [5.0, 1e-10], lambda: Ridge(5.0)),
    ("standard-principal", "ridge", [1], [0.0, 1e-10], lambda: Ridge(1e-13)),
    ("standard", "elastic", [100000, 1], [1.0, 1.0, 1e-12], lambda: ElasticNet(1.0, l1_ratio=1.0, tol=1e-13, max_iter=10**6)),
    ("squares-standard", "elastic", [100000, 4], [1.0, 0.5, 1e-12], lambda: ElasticNet(1.0, l1_ratio=0.5, tol=1e-13, max_iter=10**6)),
    ("median-standard", "elastic", [100000, 1], [0.3, 0.9, 1e-12], lambda: ElasticNet(0.3, l1_ratio=0.9, tol=1e-13, max_iter=10**6)),
    ("standard", "neighbors-mean", [10, 1], [], lambda: KNeighborsRegressor(10)),
    ("standard", "neighbors-mean-close", [10, 2], [], lambda: KNeighborsRegressor(10, weights="distance")),
    ("standard", "tree-mean", [2, 30, 2, 99, 0], [0.0], lambda: DecisionTreeRegressor(max_depth=2, min_samples_leaf=30)),
    ("standard", "tree-mean", [9, 20, 90, 99, 0], [60.0], lambda: DecisionTreeRegressor(max_depth=9, min_samples_leaf=20, min_samples_split=90, ccp_alpha=60.0)),
    ("standard-principal", "neighbors-mean", [25, 4], [], lambda: KNeighborsRegressor(25)),
]


@pytest.mark.parametrize("before,name,whole,others,model", NUMBERS, ids=[f"{one[0]}-{one[1]}" for one in NUMBERS])
def test_regressors_with_one_answer(before, name, whole, others, model):
    rows, targets, folds = diabetes(holes=0.1 if before.startswith("median") else 0.0)
    ours, answers = study(before, name, whole, others, rows, folds, targets=targets)
    scores, expected = theirs(before, model(), rows, targets, folds, "r2")
    np.testing.assert_allclose(ours, scores, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose([of_word(word) for word in answers], expected, rtol=1e-6)


def boosted(**others):
    return dict(early_stopping=False, max_leaf_nodes=None, min_samples_leaf=1, learning_rate=0.1, **others)


@pytest.mark.parametrize("data", ["iris", "wine", "cancer", "digits"])
@pytest.mark.parametrize("name", ["forest", "boosting"])
@pytest.mark.parametrize("before", ["median-standard", "gaps"])
def test_forests_and_boosting_on_classes(before, name, data):
    """With `gaps`, scikit-learn's trees get the missing values as they are."""
    rows, labels, folds = classes(data, holes=0.05)
    count, tries = int(labels.max()) + 1, max(1, int(np.sqrt(rows.shape[1])))
    if name == "forest":
        whole, model = [count, 4, 300, 40, 1, tries], RandomForestClassifier(300, random_state=0, n_jobs=-1)
    else:
        whole, model = [count, 4, 60, 3, 0, rows.shape[1]], HistGradientBoostingClassifier(max_iter=60, max_depth=3, **boosted())
    ours, answers = study(before, name, whole, [], rows, folds, labels=labels)
    scores, _ = theirs(before, model, rows, labels, folds, "accuracy")
    print(name, data, ours.mean(), scores.mean())
    assert abs(ours.mean() - scores.mean()) < 0.02
    assert (np.array([int(word) for word in answers]) == labels).mean() > 0.98


@pytest.mark.parametrize("name", ["forest-mean", "boosting-mean"])
@pytest.mark.parametrize("before", ["median-standard", "gaps"])
def test_forests_and_boosting_on_numbers(before, name):
    rows, targets, folds = diabetes(holes=0.05)
    if name == "forest-mean":
        whole, model = [0, 4, 300, 40, 5, 4], RandomForestRegressor(300, min_samples_leaf=5, max_features=4, random_state=0, n_jobs=-1)
    else:
        whole, model = [0, 4, 60, 3, 0, 10], HistGradientBoostingRegressor(max_iter=60, max_depth=3, **boosted())
    ours, _ = study(before, name, whole, [], rows, folds, targets=targets)
    scores, _ = theirs(before, model, rows, targets, folds, "r2")
    print(name, ours.mean(), scores.mean())
    assert abs(ours.mean() - scores.mean()) < 0.03
