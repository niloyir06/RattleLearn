"""Corrected chances, against `sklearn.calibration`."""

import numpy as np
import pytest
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV, _sigmoid_calibration
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from harness import close, counts, floats, matrix, run, vector


def halves(load, seed=0):
    x, y = load(return_X_y=True)
    rng = np.random.default_rng(seed)
    x = x + 1e-6 * rng.normal(size=x.shape)
    order = rng.permutation(len(x))
    cut = len(x) * 2 // 3
    return x[order[:cut]], y[order[:cut]], x[order[cut:]], y[order[cut:]]


def answers(line, classes):
    guess, chances = line.split(" | ")
    return np.array([int(word) for word in guess.split()]), floats(chances).reshape(-1, classes)


def loss(scores, truth, weights):
    """The loss of Platt, by its definition."""
    ups, downs = weights[truth == 1].sum(), weights[truth != 1].sum()
    goals = np.where(truth == 1, (ups + 1) / (ups + 2), 1 / (downs + 2))
    return lambda at: (weights * (np.logaddexp(0, at[0] * scores + at[1]) - goals * (at[0] * scores + at[1]))).sum()


def test_sigmoid():
    rng = np.random.default_rng(5)
    asked = []
    for n in (2, 5, 40, 1000):
        for scale in (1e-3, 1.0, 50.0):
            truth = rng.integers(0, 2, size=n)
            truth[:2] = 0, 1
            scores = scale * (rng.normal(size=n) + truth)
            asked.append((scores, truth, np.ones(n)))
            asked.append((scores, truth, rng.integers(0, 4, size=n) + 0.5))
    # Scores that tell the classes apart still have a best curve.
    asked.append((np.arange(20.0), (np.arange(20) > 9).astype(int), np.ones(20)))
    lines = run([" ".join(["sigmoid_curve", vector(s), counts(t), vector(w)]) for s, t, w in asked])
    for (scores, truth, weights), line in zip(asked, lines):
        ours = floats(line)
        f = loss(scores, truth, weights)
        a, b = _sigmoid_calibration(scores, truth, weights)
        # Theirs is only as good as its search, so ours has to be at least as good, and near it.
        assert f(ours) <= f([-a, -b]) + 1e-9 * (1 + abs(f([-a, -b])))
        size = np.abs(scores).max()
        close(1 / (1 + np.exp(-(ours[0] * scores + ours[1]))), 1 / (1 + np.exp(a * scores + b)), atol=2e-4)
        best = minimize(lambda at: f([at[0] / size, at[1]]), [ours[0] * size, ours[1]], tol=1e-14)
        assert f(ours) <= best.fun + 1e-9 * (1 + abs(best.fun))


def test_sigmoid_edges():
    lines = run([
        "sigmoid_curve 0 0 0",
        " ".join(["sigmoid_curve", vector([1.0, np.nan]), counts([0, 1]), vector([1, 1])]),
        " ".join(["sigmoid_curve", vector([1.0, 2.0]), counts([0, 1]), vector([1])]),
        " ".join(["sigmoid_curve", vector([1.0]), counts([0, 1]), vector([1, 1])]),
        " ".join(["sigmoid_curve", vector([0.0, 0.0]), counts([0, 1]), vector([1, 1])]),
    ])
    assert lines[1:4] == ["none"] * 3
    np.testing.assert_allclose(floats(lines[4]), [0, 0], atol=1e-7)


@pytest.mark.parametrize("load, classes", [(load_breast_cancer, 2), (load_iris, 3), (load_wine, 3)])
@pytest.mark.parametrize("method, rtol, atol", [("sigmoid", 0, 1e-3), ("isotonic", 1e-9, 1e-9)])
@pytest.mark.parametrize("kind", ["near", "bayes"])
def test_calibrated_on_folds(load, classes, method, rtol, atol, kind):
    if (load, method, kind) == (load_breast_cancer, "isotonic", "bayes"):
        pytest.skip("scikit-learn takes chances that are closer than 1e-15 for the same one, see the test below")
    x, y, points, _ = halves(load)
    line = run([" ".join(["calibrated", kind, method, str(classes), "4", str(x.shape[1]), matrix(x), counts(y), matrix(points)])])[0]
    guess, chances = answers(line, classes)
    model = KNeighborsClassifier(7, algorithm="brute") if kind == "near" else GaussianNB()
    theirs = CalibratedClassifierCV(model, method=method, cv=StratifiedKFold(4)).fit(x, y).predict_proba(points)
    close(chances, theirs, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(guess, chances.argmax(axis=1))
    np.testing.assert_allclose(chances.sum(axis=1), 1, rtol=1e-12)


@pytest.mark.parametrize("load, classes", [(load_breast_cancer, 2), (load_wine, 3)])
@pytest.mark.parametrize("method, atol", [("sigmoid", 1e-3), ("isotonic", 1e-9)])
def test_calibrated_on_other_rows(load, classes, method, atol):
    x, y, others, labels = halves(load)
    words = ["frozen", "bayes", method, str(classes), "0", str(x.shape[1]), matrix(x), counts(y), matrix(others), matrix(others), counts(labels)]
    guess, chances = answers(run([" ".join(words)])[0], classes)
    model = GaussianNB().fit(x, y)
    theirs = CalibratedClassifierCV(FrozenEstimator(model), method=method).fit(others, labels).predict_proba(others)
    if method == "isotonic" and classes == 2:
        # scikit-learn takes chances that are closer than 1e-15 for the same one. By their ranks, they are all told apart.
        ranks = np.unique(model.predict_proba(others)[:, 1], return_inverse=True)[1].astype(float)
        ups = IsotonicRegression().fit(ranks, labels).predict(ranks)
        theirs = np.column_stack([1 - ups, ups])
    close(chances, theirs, rtol=0, atol=atol)


def test_bad_folds():
    rows, labels = matrix(np.zeros((4, 1))), counts([0, 1, 0, 1])
    lines = run([f"calibrated bayes isotonic 2 {count} 1 {rows} {labels} {rows}" for count in (0, 1, 9)])
    assert len(lines) == 3
