"""Votes, means, bagging and stacking, against `sklearn.ensemble`."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from harness import close, counts, floats, matrix, run, vector


def halves(load, seed=0):
    x, y = load(return_X_y=True)
    rng = np.random.default_rng(seed)
    x = x + 1e-6 * rng.normal(size=x.shape)  # Without equal rows, no neighbors are at the same distance.
    order = rng.permutation(len(x))
    cut = len(x) * 2 // 3
    return x[order[:cut]], y[order[:cut]], x[order[cut:]]


def team(kind, classes, x, y, points, weights=(), *more):
    return " ".join(["team", kind, str(classes), str(x.shape[1]), matrix(x), counts(y), matrix(points), vector(weights), *map(str, more)])


def number_team(kind, x, y, points, weights=(), *more):
    return " ".join(["number_team", kind, str(x.shape[1]), matrix(x), vector(y), matrix(points), vector(weights), *map(str, more)])


def answers(line, classes):
    guess, chances = line.split(" | ")
    return np.array([int(word) for word in guess.split()]), floats(chances).reshape(-1, classes)


def three():
    return [
        ("line", make_pipeline(StandardScaler(), LogisticRegression(C=0.5, solver="newton-cholesky", tol=1e-12, max_iter=10_000))),
        ("bayes", GaussianNB()), ("near", KNeighborsClassifier(5, algorithm="brute")),
    ]


@pytest.mark.parametrize("weights", [(), (1.0, 2.0, 0.5), (0.0, 0.0, 3.0)])
def test_votes(weights):
    x, y, points = halves(load_breast_cancer)
    hard, soft = run([team("hard", 2, x, y, points, weights), team("soft", 2, x, y, points, weights)])
    theirs = VotingClassifier(three(), voting="hard", weights=weights or None).fit(x, y)
    np.testing.assert_array_equal(answers(hard, 2)[0], theirs.predict(points))
    theirs = VotingClassifier(three(), voting="soft", weights=weights or None).fit(x, y)
    guess, chances = answers(soft, 2)
    np.testing.assert_array_equal(guess, theirs.predict(points))
    close(chances, theirs.predict_proba(points), rtol=1e-6)


@pytest.mark.parametrize("load", [load_iris, load_wine])
def test_votes_of_a_list(load):
    x, y, points = halves(load)
    guess, chances = answers(run([team("several", 3, x, y, points)])[0], 3)
    theirs = VotingClassifier([(str(k), KNeighborsClassifier(k, algorithm="brute")) for k in (3, 5, 9)], voting="soft").fit(x, y)
    close(chances, theirs.predict_proba(points), rtol=1e-12)
    np.testing.assert_array_equal(guess, theirs.predict(points))


def sampled(rows, count, size, repeats, seed):
    """The samples by their definition, with NumPy's generator."""
    random = np.random.RandomState(seed)
    return [random.randint(0, rows, size or rows) if repeats else random.permutation(rows)[:size or rows] for _ in range(count)]


ASKED = [(12, 0, 1, 5), (7, 40, 1, 0), (9, 60, 0, 3)]


def test_samples():
    for (count, size, repeats, seed), line in zip(ASKED, run([f"samples 97 {' '.join(map(str, one))}" for one in ASKED])):
        ours = [[int(word) for word in part.split()] for part in line.split("|")]
        assert ours == [list(one) for one in sampled(97, count, size, repeats, seed)]
    assert run(["samples 0 2 0 1 0", "samples 0 0 0 0 0"])[1] == ""


@pytest.mark.parametrize("asked", ASKED)
def test_bagging(asked):
    x, y, points = halves(load_breast_cancer)
    x, points = x[:, :8], points[:, :8]
    guess, chances = answers(run([team("bagged", 2, x, y, points, (), *asked)])[0], 2)
    theirs = np.mean([GaussianNB().fit(x[places], y[places]).predict_proba(points) for places in sampled(len(x), *asked)], axis=0)
    close(chances, theirs, rtol=1e-7)
    np.testing.assert_array_equal(guess, theirs.argmax(axis=1))
    x, y, points = halves(load_diabetes)
    ours = floats(run([number_team("bagged", x, y, points, (), *asked)])[0])
    close(ours, np.mean([Ridge().fit(x[places], y[places]).predict(points) for places in sampled(len(x), *asked)], axis=0), rtol=1e-7)


@pytest.mark.parametrize("weights", [(), (1.0, 3.0)])
def test_means(weights):
    x, y, points = halves(load_diabetes)
    theirs = VotingRegressor([("ridge", Ridge()), ("near", KNeighborsRegressor(5, algorithm="brute"))], weights=weights or None).fit(x, y)
    close(floats(run([number_team("mean", x, y, points, weights)])[0]), theirs.predict(points), rtol=1e-7)


@pytest.mark.parametrize("count", [2, 5])
def test_stacking(count):
    x, y, points = halves(load_breast_cancer)
    x, points = x[:, 1:9], points[:, 1:9]
    guess, chances = answers(run([team("stacked", 2, x, y, points, (), count)])[0], 2)
    theirs = StackingClassifier(three()[1:], LogisticRegression(tol=1e-12, max_iter=10_000), cv=StratifiedKFold(count)).fit(x, y)
    close(chances, theirs.predict_proba(points), rtol=1e-6)
    np.testing.assert_array_equal(guess, theirs.predict(points))
    x, y, points = halves(load_diabetes)
    theirs = StackingRegressor([("ridge", Ridge()), ("near", KNeighborsRegressor(5, algorithm="brute"))], Ridge(0.1), cv=KFold(count)).fit(x, y)
    close(floats(run([number_team("stacked", x, y, points, (), count)])[0]), theirs.predict(points), rtol=1e-6)


def test_stacking_of_three_classes():
    x, y, points = halves(load_wine)
    guess, chances = answers(run([team("stacked-all", 3, x, y, points, (), 4)])[0], 3)
    theirs = StackingClassifier(three()[1:], GaussianNB(), cv=StratifiedKFold(4)).fit(x, y)
    close(chances, theirs.predict_proba(points), rtol=1e-5)
    np.testing.assert_array_equal(guess, theirs.predict(points))


def test_odd_requests():
    x, y, points = halves(load_iris)
    y = np.minimum(y, 1)
    lines = run([
        team("stacked", 2, x, y, points, (), 0), team("stacked", 2, x, y, points, (), 1), team("bagged", 2, x, y, points, (), 0, 0, 1, 0),
        team("hard", 2, x, y, points, (1.0,)), team("soft", 0, x, y, points), team("soft", 2, x[:0], y[:0], points), team("bagged", 2, x[:0], y[:0], points, (), 3, 0, 1, 0),
        number_team("mean", x, y.astype(float), points, (np.nan, 1.0)), number_team("stacked", x, y[:5].astype(float), points, (), 3),
    ])
    assert not any(line.startswith("unknown") for line in lines)
    # Without members there is nothing to divide by.
    assert np.isnan(answers(lines[2], 2)[1]).all()
    # With a single weight only the first member counts.
    np.testing.assert_array_equal(answers(lines[3], 2)[0], three()[0][1].fit(x, y).predict(points))
