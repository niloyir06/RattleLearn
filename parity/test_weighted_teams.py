"""Votes, means, stacks and corrected classifiers that learn from rows with weights, against `sample_weight` of scikit-learn."""

import bisect
import itertools

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.ensemble import BaggingClassifier, StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

import histogram as plain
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


# ---- Bagging draws the rows by their weights


def heavy_samples(weights, count, size, repeats, seed):
    """The samples by their definition. Without repeats, each round draws as many rows as are missing."""
    random, size = np.random.RandomState(seed), size or len(weights)
    heavies = plain.draw_weights(list(map(float, weights)), dict(bootstrap=True))
    if not heavies:
        return [random.randint(0, len(weights), size).tolist() if repeats else random.permutation(len(weights))[:size].tolist() for _ in range(count)]

    def draws(left, wanted):
        sums, out = list(itertools.accumulate(left)), []
        for _ in range(wanted):
            high, low = (int(word) for word in random.randint(0, 2**32, 2, dtype=np.uint32))
            out.append(bisect.bisect_right(sums, (high * 2**32 + low) * sums[-1] // 2**64))
        return out

    all_of_them = []
    for _ in range(count):
        if repeats:
            all_of_them.append(draws(heavies, size))
            continue
        left, out = list(heavies), []
        while len(out) < size:
            before = len(out)
            for at in draws(left, size - len(out)):
                if at < len(left) and left[at]:
                    left[at] = 0
                    out.append(at)
            if len(out) == before:
                return None
        all_of_them.append(out)
    return all_of_them


def samples_of(requests):
    lines = run([f"heavy_samples {vector(weights)} {count} {size} {int(repeats)} {seed}" for weights, count, size, repeats, seed in requests])
    return [None if line == "none" else [[int(word) for word in part.split()] for part in line.split("|")] for line in lines]


def test_samples_by_their_definition():
    rng, requests, short = np.random.default_rng(3), [], 0
    for index in range(200):
        rows = int(rng.integers(1, 40))
        weights = rng.random(rows) ** 4 * 10.0 ** rng.integers(-5, 6) if index % 4 else np.full(rows, rng.random() + 0.1)
        if index % 4 == 1:
            weights[rng.random(rows) < 0.4] = 0.0
            weights[0] = 1.0
        size = int(rng.choice([0, 1, rows, (rows + 1) // 2]))
        requests.append((weights, int(rng.integers(1, 5)), size, bool(index // 4 % 2), int(rng.integers(0, 2**32))))
    for ours, asked in zip(samples_of(requests), requests):
        assert ours == heavy_samples(*asked)
        short += ours is None
    assert short > 5


@pytest.mark.parametrize("repeats, size", [(True, 4), (False, 3), (False, 6)])
def test_samples_come_as_often_as_those_of_numpy(repeats, size):
    """How often each row comes, and how often each pair of rows does, within five times the error that chance makes."""
    weights, count = np.array([5.0, 1.0, 0.0, 0.25, 3.0, 1.0, 9.0, 0.5]), 40000
    ours = np.array(samples_of([(weights, count, size, repeats, 11)])[0])
    random = np.random.default_rng(1)
    theirs = np.array([random.choice(8, size, replace=repeats, p=weights / weights.sum()) for _ in range(count)])
    first, second = (np.array([[row == k for k in range(8)] for row in one.T]).sum(axis=0).T for one in (ours, theirs))
    for mine, other in ((first, second), (first[:, :, None] * first[:, None, :], second[:, :, None] * second[:, None, :])):
        error = 5 * np.sqrt((mine.var(axis=0) + other.var(axis=0)) / count) + 1e-9
        assert (np.abs(mine.mean(axis=0) - other.mean(axis=0)) <= error).all()


@pytest.mark.parametrize("asked", [(9, 0, 1, 4), (5, 30, 0, 2)])
def test_bagging(asked):
    """Each member learns from the rows of its sample, which all count the same."""
    x, y, weights, points = parts(load_breast_cancer)
    settings = " ".join(map(str, asked))
    guess, chances = answers(run([f"{ask('bagged', 2, x, y, weights, points)} {settings}"])[0], 2)
    theirs = np.mean([GaussianNB().fit(x[places], y[places]).predict_proba(points) for places in heavy_samples(weights, *asked)], axis=0)
    close(chances, theirs, rtol=1e-7)
    np.testing.assert_array_equal(guess, theirs.argmax(axis=1))
    none = [ask("bagged", 2, x, y, weights, points) + " 3 0 0 1", ask("bagged", 2, x, y, -weights, points) + " 3 0 1 1", ask("bagged", 2, x, y, weights[1:], points) + " 3 0 1 1"]
    assert run(none) == ["none"] * 3


def test_bagging_against_scikit_learn():
    """The mean of many members, within five times its error. The weights are far from even, so that they matter."""
    x, y = load_diabetes(return_X_y=True)
    labels, x, weights = (y > 140).astype(int), x[:, :5], np.where(x[:, 2] > 0.02, 9.0, 0.3)
    count, points = 1500, x[:40]
    _, chances = answers(run([f"{ask('bagged', 2, x, labels, weights, points)} {count} 40 1 6"])[0], 2)
    model = BaggingClassifier(GaussianNB(), count, max_samples=40, random_state=0).fit(x, labels, sample_weight=weights)
    each = np.array([one.predict_proba(points)[:, 1] for one in model.estimators_])
    assert (np.abs(chances[:, 1] - each.mean(axis=0)) < 5 * each.std(axis=0) * np.sqrt(2 / count) + 1e-4).all()
    even = np.mean([GaussianNB().fit(x[places], labels[places]).predict_proba(points)[:, 1] for places in np.random.default_rng(0).integers(0, len(x), (400, 40))], axis=0)
    assert np.abs(even - each.mean(axis=0)).max() > 0.05
