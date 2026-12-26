"""Lasso, ElasticNet and one-vs-rest logistic regression, against scikit-learn's."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_digits, load_iris, load_wine
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from harness import close, counts, floats, matrix, of_word, run, to_word, vector


def elastic(x, y, alpha, share, tolerance=1e-10, rounds=20000, threads=1):
    words = " ".join(map(to_word, [alpha, share, tolerance]))
    return f"elastic {threads} {x.shape[1]} {rounds} {words} {matrix(x)} {vector(y)}"


def cases(seed, count=60):
    rng = np.random.default_rng(seed)
    made = []
    for _ in range(count):
        height, width = int(rng.integers(5, 120)), int(rng.integers(1, 15))
        x = rng.normal(size=(height, width)) + rng.normal(size=width)
        weights = rng.normal(size=width) * (rng.random(width) < 0.5)
        made.append((x, x @ weights + 3 + 0.2 * rng.normal(size=height)))
    return made


def objective(x, y, alpha, share, weights, intercept):
    left = y - x @ weights - intercept
    return left @ left / (2 * len(y)) + alpha * (share * np.abs(weights).sum() + (1 - share) / 2 * weights @ weights)


@pytest.mark.parametrize("alpha", [0.001, 0.05, 1.0])
@pytest.mark.parametrize("share", [0.1, 0.5, 1.0])
def test_elastic(alpha, share):
    all_cases = cases(1)
    for (x, y), line in zip(all_cases, run([elastic(x, y, alpha, share) for x, y in all_cases])):
        width = x.shape[1]
        ours = floats(line)
        model = ElasticNet(alpha=alpha, l1_ratio=share, tol=1e-14, max_iter=200000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x, y)
        weights, intercept = ours[:width], ours[width]
        mine, theirs = (objective(x, y, alpha, share, *found) for found in [(weights, intercept), (model.coef_, model.intercept_)])
        assert mine <= theirs * (1 + 1e-9)
        if len(y) > 2 * width:
            close(weights, model.coef_, rtol=1e-6, atol=1e-7)
            close(intercept, model.intercept_, rtol=1e-6, atol=1e-6)
            assert ((weights == 0) == (np.abs(model.coef_) < 1e-12)).all()
        close(ours[width + 1:], x @ weights + intercept, rtol=1e-9, atol=1e-9)


def test_diabetes():
    x, y = load_diabetes(return_X_y=True)
    for alpha in [0.01, 0.1, 1.0]:
        one, four = run([elastic(x, y, alpha, 1.0), elastic(x, y, alpha, 1.0, threads=4)])
        assert one == four
        model = Lasso(alpha=alpha, tol=1e-12, max_iter=100000).fit(x, y)
        close(floats(one)[:10], model.coef_, rtol=1e-6, atol=1e-6)


def test_a_great_penalty_leaves_no_weights():
    x, y = cases(3)[0]
    ours = floats(run([elastic(x, y, 1e6, 1.0)])[0])
    assert (ours[: x.shape[1]] == 0).all()
    close(ours[x.shape[1]], y.mean())


def test_refusals():
    x, y = cases(4)[1]
    hole = x.copy()
    hole[0, 0] = np.nan
    lines = run([elastic(x, y, 0.001, 1.0, rounds=0), elastic(hole, y, 0.1, 1.0), elastic(x, np.append(y[1:], np.inf), 0.1, 1.0)])
    assert lines == ["none"] * 3


def rest(x, labels, classes, c, threads=1, tolerance=1e-8):
    return f"one_vs_rest {threads} {classes} {x.shape[1]} 100 {to_word(c)} {to_word(tolerance)} {matrix(x)} {counts(labels)} {matrix(x)}"


@pytest.mark.parametrize("load", [load_iris, load_wine, load_digits])
def test_one_vs_rest(load):
    x, labels = load(return_X_y=True)
    x = (x - x.mean(0)) / np.where(x.std(0) == 0, 1, x.std(0))
    classes, width = labels.max() + 1, x.shape[1]
    one, four = run([rest(x, labels, classes, 0.5), rest(x, labels, classes, 0.5, threads=4)])
    assert one == four
    words = one.split()
    lines = np.array([of_word(word) for word in words[: classes * (width + 1)]]).reshape(classes, width + 1)
    answers = np.array([int(word) for word in words[classes * (width + 1):]])
    model = OneVsRestClassifier(LogisticRegression(C=0.5, tol=1e-10, max_iter=10000, solver="newton-cholesky")).fit(x, labels)
    for line, theirs in zip(lines, model.estimators_):
        close(line[:-1], theirs.coef_[0], rtol=1e-5, atol=1e-6)
        close(line[-1], theirs.intercept_[0], rtol=1e-5, atol=1e-6)
    assert (answers == model.predict(x)).all()


def test_one_vs_rest_refuses():
    x, labels = load_iris(return_X_y=True)
    x = x.copy()
    x[3, 2] = np.nan
    assert run([rest(x, labels, 3, 1.0)]) == ["none"]
