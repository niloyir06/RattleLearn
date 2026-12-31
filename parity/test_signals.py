"""Chances made of the heights of support vector machines and other models, against `CalibratedClassifierCV`, which learns from a decision
function wherever there is one."""

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from harness import close, counts, floats, matrix, run, to_word, vector
from test_machines import LINEAR, REAL, poly, rbf, theirs_of, words_of

METHODS = ["sigmoid", "isotonic"]


def halves(name, scaled=True):
    x, y = REAL[name](return_X_y=True)
    rng = np.random.default_rng(3)
    x = x + 1e-6 * rng.normal(size=x.shape)  # so that no two rows are the same
    if scaled:
        x = StandardScaler().fit_transform(x)
    order = rng.permutation(len(x))
    cut = len(x) * 2 // 3
    return x[order[:cut]], y[order[:cut]], x[order[cut:]]


def request(kind, x, y, points, method="none", kernel=LINEAR, c=1.0, rounds=10_000_000, threads=1, classes=None, count=4, weights=()):
    classes = int(y.max()) + 1 if classes is None else classes
    return (f"vector-chances {kind} {words_of(kernel)} {to_word(c)} {rounds} {threads} {method} {classes} {count} {x.shape[1]} "
            f"{matrix(x)} {counts(y)} {vector(weights)} {matrix(points)}")


def chances_of(line, classes):
    assert line != "none"
    guess, chances = line.split(" | ")
    return np.array([int(word) for word in guess.split()]), floats(chances).reshape(-1, classes)


def check(line, x, y, points, model, method, atol, weights=None):
    guess, chances = chances_of(line, int(y.max()) + 1)
    theirs = CalibratedClassifierCV(model, method=method, cv=StratifiedKFold(4)).fit(x, y, sample_weight=weights).predict_proba(points)
    close(chances, theirs, rtol=0, atol=atol)
    np.testing.assert_array_equal(guess, chances.argmax(axis=1))
    np.testing.assert_allclose(chances.sum(axis=1), 1, rtol=1e-12)


def near(method):
    # scikit-learn's search for a sigmoid stops early, so ours is the better one. See test_calibration.py.
    # An isotonic curve can be steep between two pieces that are close together, which makes the last digits of the heights count more.
    return 2e-3 if method == "sigmoid" else 2e-5


@pytest.mark.parametrize("name", ["cancer", "wine", "iris", "digits"])
@pytest.mark.parametrize("method", METHODS)
def test_machines(name, method):
    x, y, points = halves(name)
    kernels = [LINEAR, rbf(1 / x.shape[1]), poly(1 / x.shape[1], 1.0, 2)]
    for kernel, line in zip(kernels, run([request("machine", x, y, points, method, kernel) for kernel in kernels])):
        check(line, x, y, points, SVC(tol=1e-8, **theirs_of(kernel)), method, near(method))


@pytest.mark.parametrize("name", ["cancer", "wine"])
@pytest.mark.parametrize("method", METHODS)
def test_machines_with_weights(name, method):
    x, y, points = halves(name)
    weights = np.random.default_rng(1).integers(1, 5, size=len(x)) / 2
    line = run([request("machine", x, y, points, method, rbf(0.05), weights=weights)])[0]
    check(line, x, y, points, SVC(tol=1e-8, gamma=0.05), method, near(method), weights)


@pytest.mark.parametrize("name", ["cancer", "wine"])
@pytest.mark.parametrize("method", METHODS)
def test_machines_after_a_scaler(name, method):
    x, y, points = halves(name, scaled=False)
    line = run([request("scaled", x, y, points, method, rbf(0.05), c=2.0)])[0]
    check(line, x, y, points, make_pipeline(StandardScaler(), SVC(C=2.0, tol=1e-8, gamma=0.05)), method, near(method))


@pytest.mark.parametrize("name", ["cancer", "wine", "iris"])
@pytest.mark.parametrize("method", METHODS)
def test_lines(name, method):
    x, y, points = halves(name)
    line = run([request("lines", x, y, points, method, c=0.1, rounds=100)])[0]
    # A great `intercept_scaling` leaves next to none of the penalty of the intercept, which ours doesn't have.
    model = LinearSVC(C=0.1, tol=1e-9, max_iter=1_000_000, dual=False, intercept_scaling=1000.0)
    check(line, x, y, points, model, method, 2e-3 if method == "sigmoid" else 1e-4)


@pytest.mark.parametrize("method", METHODS)
def test_logistic_models(method):
    x, y, points = halves("cancer")
    lines = run([request("logistic", x, y, points, method, rounds=100), request("softmax", x, y, points, method, c=0.5, rounds=100)])
    # Two lines share the penalty of one, so half the strength is as much.
    for line in lines:
        check(line, x, y, points, LogisticRegression(tol=1e-10, max_iter=10_000), method, near(method))
    x, y, points = halves("wine")
    lines = run([request("each", x, y, points, method, rounds=100), request("softmax", x, y, points, method, rounds=100)])
    each = OneVsRestClassifier(LogisticRegression(tol=1e-10, max_iter=10_000))
    for line, model in zip(lines, [each, LogisticRegression(tol=1e-10, max_iter=10_000)]):
        check(line, x, y, points, model, method, near(method))


def test_signals_are_decision_functions():
    for name in ("cancer", "wine"):
        x, y, points = halves(name)
        classes = int(y.max()) + 1
        softly = LogisticRegression(C=1.0 if classes > 2 else 2.0, tol=1e-10, max_iter=10_000)
        models = [("machine", SVC(kernel="linear", tol=1e-8), 1.0, 1e-5), ("softmax", softly, 1.0, 1e-5)]
        if classes == 2:
            models.append(("logistic", LogisticRegression(tol=1e-10, max_iter=10_000), 1.0, 1e-5))
        lines = run([request(kind, x, y, points, c=c, rounds=10_000 if kind != "machine" else 10_000_000) for kind, _, c, _ in models])
        for (kind, model, _, atol), line in zip(models, lines):
            ours = floats(line).reshape(len(points), classes)
            theirs = model.fit(x, y).decision_function(points)
            if classes == 2:
                close(ours[:, 1], theirs, rtol=1e-5, atol=atol)
                np.testing.assert_array_equal(ours[:, 0], 0 - ours[:, 1])
            else:
                close(ours, theirs, rtol=1e-5, atol=atol)


def test_signals_of_trees():
    for name in ("cancer", "wine"):
        x, y, points = halves(name)
        classes = int(y.max()) + 1
        boosted, extra = run([request(kind, x, y, points) for kind in ("boosted", "extra")])
        sums, shares = (floats(line).reshape(len(points), classes) for line in (boosted, extra))
        np.testing.assert_allclose(shares.sum(axis=1), 1, rtol=1e-12)
        assert np.abs(sums.sum(axis=1)).max() < 1e-9 if classes == 2 else sums.min() < 0  # not chances, but sums over the trees
        for line in run([request(kind, x, y, points, method) for kind in ("boosted", "extra") for method in METHODS]):
            guess, chances = chances_of(line, classes)
            np.testing.assert_allclose(chances.sum(axis=1), 1, rtol=1e-12)
            truth = SVC().fit(x, y).predict(points)
            assert np.mean(guess == truth) > 0.9


def test_what_cannot_be_fitted():
    x, y, points = halves("cancer")
    lines = run([
        request("machine", x, y, points, "sigmoid", rounds=1),  # no search ends
        request("machine", x, y, points, "sigmoid", weights=np.full(len(x), -1.0)),
        request("lines", x, y, points, "isotonic", c=np.nan, rounds=100),
    ])
    assert lines == ["none"] * 3


def test_threads_change_nothing():
    x, y, points = halves("wine")
    for kind, rounds in (("machine", 10_000_000), ("lines", 100), ("softmax", 100)):
        assert len(set(run([request(kind, x, y, points, "sigmoid", rounds=rounds, threads=threads) for threads in (1, 2, 5)]))) == 1
