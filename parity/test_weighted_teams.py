"""Votes, means, stacks and corrected classifiers that learn from rows with weights, against `sample_weight` of scikit-learn."""

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from harness import close, counts, floats, matrix, run, vector


def parts(load, seed=0):
    x, y = load(return_X_y=True)
    rng = np.random.default_rng(seed)
    x = StandardScaler().fit_transform(x)[:, :8]
    order = rng.permutation(len(x))
    cut = len(x) * 2 // 3
    weights = rng.integers(0, 4, cut) * 0.75  # Some rows don't count at all.
    return x[order[:cut]], y[order[:cut]], weights, x[order[cut:]]


def ask(kind, classes, x, y, weights, points):
    return " ".join(["weighted_team", kind, str(classes), str(x.shape[1]), matrix(x), counts(y), vector(weights), matrix(points)])


def ask_numbers(kind, x, y, weights, points):
    return " ".join(["weighted_number_team", kind, str(x.shape[1]), matrix(x), vector(y), vector(weights), matrix(points)])


def answers(line, classes):
    guess, chances = line.split(" | ")
    return np.array([int(word) for word in guess.split()]), floats(chances).reshape(-1, classes)


def line(c):
    return LogisticRegression(C=c, solver="newton-cholesky", tol=1e-12, max_iter=10_000)


def model(kind, classes):
    members = [("line", line(0.5)), ("bayes", GaussianNB())]
    folds = StratifiedKFold(4)
    if kind in ("hard", "soft"):
        return VotingClassifier(members, voting=kind, weights=[1, 2])
    if kind == "stacked":
        return StackingClassifier(members, line(1.0), cv=folds)
    return CalibratedClassifierCV(GaussianNB(), method=kind, cv=folds)


@pytest.mark.parametrize("kind", ["hard", "soft", "stacked", "sigmoid"])
def test_two_classes(kind):
    x, y, weights, points = parts(load_breast_cancer)
    guess, chances = answers(run([ask(kind, 2, x, y, weights, points)])[0], 2)
    theirs = model(kind, 2).fit(x, y, sample_weight=weights)
    np.testing.assert_array_equal(guess, theirs.predict(points))
    if kind != "hard":
        close(chances, theirs.predict_proba(points), rtol=0, atol=1e-3 if kind == "sigmoid" else 1e-7)
        # The weights matter: without them, the chances are others.
        plain = model(kind, 2).fit(x, y).predict_proba(points)
        assert np.abs(plain - chances).max() > 1e-2


@pytest.mark.parametrize("load", [load_iris, load_wine])
@pytest.mark.parametrize("kind, atol", [("sigmoid", 2e-3), ("isotonic", 1e-9)])
def test_more_classes(load, kind, atol):
    x, y, weights, points = parts(load)
    _, chances = answers(run([ask(kind, 3, x, y, weights, points)])[0], 3)
    close(chances, model(kind, 3).fit(x, y, sample_weight=weights).predict_proba(points), rtol=0, atol=atol)


def test_numbers():
    x, y, weights, points = parts(load_diabetes)
    members = [(str(alpha), Ridge(alpha)) for alpha in (0.1, 1.0, 30.0)]
    mean, stacked = (floats(one) for one in run([ask_numbers(kind, x, y, weights, points) for kind in ("mean", "stacked")]))
    close(mean, VotingRegressor(members, weights=[1, 2, 0.5]).fit(x, y, sample_weight=weights).predict(points), rtol=1e-7)
    theirs = StackingRegressor(members, Ridge(0.1), cv=KFold(5)).fit(x, y, sample_weight=weights)
    close(stacked, theirs.predict(points), rtol=1e-6)


@pytest.mark.parametrize("kind", ["hard", "soft", "stacked", "sigmoid", "isotonic", "mean", "stack"])
def test_weights_that_are_not_usable(kind):
    if kind in ("mean", "stack"):
        x, y, weights, points = parts(load_diabetes)
        asked = lambda by: ask_numbers(kind, x, y, by, points[:3])
    else:
        x, y, weights, points = parts(load_breast_cancer)
        asked = lambda by: ask(kind, 2, x, y, by, points[:3])
    negative, lost = weights.copy(), weights.copy()
    negative[3], lost[3] = -1, np.nan
    bad = [weights[:-1], np.append(weights, 1.0), negative, lost, 0 * weights, np.full(len(weights), np.inf), []]
    lines = run([asked(by) for by in [weights, *bad]])
    assert lines[0] != "none"
    assert lines[1:] == ["none"] * len(bad)
