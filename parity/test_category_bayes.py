"""Naive Bayes for yes and no and for categories, against `BernoulliNB` and `CategoricalNB`."""

import math

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.naive_bayes import BernoulliNB, CategoricalNB

from harness import close, counts, floats, matrix, run, to_word, vector

DATA = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


def yes_no(rows, labels, points, classes, alpha=1.0, limit=0.0, even=False, weights=(), threads=1):
    return (f"every-yes-no {classes} {to_word(alpha)} {to_word(limit)} {int(even)} {threads} {np.shape(rows)[1]} "
            f"{matrix(rows)} {counts(labels)} {vector(weights)} {matrix(points)}")


def categories(rows, labels, points, classes, alpha=1.0, least=0, even=False, weights=(), threads=1):
    return (f"every-category {classes} {to_word(alpha)} {least} {int(even)} {threads} {np.shape(rows)[1]} "
            f"{matrix(rows)} {counts(labels)} {vector(weights)} {matrix(points)}")


def check(line, model, points, classes, rtol):
    assert line != "none"
    found, chances = line.split(" | ")
    expected = np.zeros((len(points), classes))
    expected[:, model.classes_] = model.predict_proba(points)  # scikit-learn doesn't know of absent classes.
    chances = floats(chances).reshape(expected.shape)
    close(chances, expected, rtol=rtol, atol=1e-13)
    # Of two classes that are as likely but for rounding, either may be the answer.
    top = np.sort(expected, axis=1)
    sure = np.ones(len(points), bool) if classes < 2 else top[:, -1] - top[:, -2] > 1e-9
    assert (np.array(found.split(), int) == model.predict(points))[sure].all()


def weights_for(rng, size, round):
    if round % 2 == 0:
        return None
    weights = rng.choice([0.0, 0.5, 1.0, 2.0, 0.1], size=size)
    weights[0] = 1.0
    return weights


@pytest.mark.parametrize("name", DATA)
@pytest.mark.parametrize("threads", [1, 3])
def test_yes_no_real(name, threads):
    x, y = DATA[name](return_X_y=True)
    classes = max(y) + 1
    for alpha, limit, even in ((1.0, float(np.median(x)), False), (0.01, 1.0, True), (1e-3, 2.0, False)):
        model = BernoulliNB(alpha=alpha, binarize=limit, fit_prior=not even).fit(x, y)
        check(run([yes_no(x, y, x, classes, alpha, limit, even, threads=threads)])[0], model, x, classes, 1e-9)


def test_yes_no_small_alpha():
    """scikit-learn gets the chance of a no from the rounded logarithm of the chance of a yes. If that is nearly 1, few digits
    are left. So this compares with the same formula in longer floats."""
    x, y = load_digits(return_X_y=True)
    alpha, yes = np.longdouble(1e-10), (x > 2.0).astype(np.longdouble)
    totals = np.bincount(y).astype(np.longdouble)[:, None]
    sums = np.array([yes[y == c].sum(axis=0) for c in range(10)])
    chance = (sums + alpha) / (totals + 2 * alpha)
    heights = yes @ np.log(chance).T + (1 - yes) @ np.log((totals - sums + alpha) / (totals + 2 * alpha)).T + np.log(totals[:, 0] / len(y))
    expected = np.exp(heights - heights.max(axis=1, keepdims=True))
    expected = (expected / expected.sum(axis=1, keepdims=True)).astype(float)
    ours = floats(run([yes_no(x, y, x, 10, 1e-10, 2.0)])[0].split(" | ")[1]).reshape(expected.shape)
    close(ours, expected, rtol=1e-10, atol=1e-300)
    close(BernoulliNB(alpha=1e-10, binarize=2.0).fit(x, y).predict_proba(x), expected, rtol=1e-2, atol=1e-13)


def test_yes_no_random():
    rng = np.random.default_rng(1)
    requests, models = [], []
    for round in range(120):
        size, width, classes = int(rng.integers(1, 60)), int(rng.integers(1, 7)), int(rng.integers(1, 5))
        rows, labels = rng.normal(size=(size, width)), rng.integers(0, classes, size=size)
        if round % 3 == 0:
            rows = np.sign(rows)  # The limit itself is a no.
            rows[:, 0] = 1.0
        points, weights = rng.normal(size=(9, width)), weights_for(rng, size, round)
        alpha, limit, even = float(rng.choice([1.0, 0.1, 1e-3, 5.0])), float(rng.choice([0.0, 1.0, 0.3])), bool(rng.integers(0, 2))
        requests.append(yes_no(rows, labels, points, classes, alpha, limit, even, () if weights is None else weights))
        models.append((BernoulliNB(alpha=alpha, binarize=limit, fit_prior=not even), rows, labels, weights, points, classes, even))
    for line, (model, rows, labels, weights, points, classes, even) in zip(run(requests), models):
        if weights is not None and even:  # scikit-learn takes a class whose rows have no weight for as likely as the others.
            rows, labels, weights = rows[weights > 0], labels[weights > 0], weights[weights > 0]
        check(line, model.fit(rows, labels, weights), points, classes, 1e-9)


@pytest.mark.parametrize("name", DATA)
@pytest.mark.parametrize("threads", [1, 3])
def test_categories_real(name, threads):
    x, y = DATA[name](return_X_y=True)
    x, classes = np.floor(np.clip(x, 0, 300)), max(y) + 1
    for alpha, least, even in ((1.0, None, False), (0.01, 20, True), (1e-10, None, False)):
        model = CategoricalNB(alpha=alpha, min_categories=least, fit_prior=not even).fit(x, y)
        check(run([categories(x, y, x, classes, alpha, least or 0, even, threads=threads)])[0], model, x, classes, 1e-9)


def test_categories_random():
    rng = np.random.default_rng(2)
    requests, models = [], []
    for round in range(120):
        size, width, classes = int(rng.integers(1, 60)), int(rng.integers(1, 7)), int(rng.integers(1, 5))
        rows, labels = rng.integers(0, 6, size=(size, width)) + (0.5 if round % 3 == 0 else 0.0), rng.integers(0, classes, size=size)
        points, weights = rng.integers(0, 7, size=(9, width)), weights_for(rng, size, round)
        alpha, even = float(rng.choice([1.0, 0.1, 1e-3, 5.0])), bool(rng.integers(0, 2))
        requests.append(categories(rows, labels, points, classes, alpha, 7, even, () if weights is None else weights))
        models.append((CategoricalNB(alpha=alpha, fit_prior=not even, min_categories=7), rows, labels, weights, points, classes, even))
    for line, (model, rows, labels, weights, points, classes, even) in zip(run(requests), models):
        if weights is not None and even:  # scikit-learn takes a class whose rows have no weight for as likely as the others.
            rows, labels, weights = rows[weights > 0], labels[weights > 0], weights[weights > 0]
        check(line, model.fit(rows, labels, weights), points, classes, 1e-10)


def test_unknown_categories():
    """A category that no row had says nothing. scikit-learn stops with an error there."""
    rows, labels = np.array([[0.0], [0.0], [1.0]]), [0, 0, 1]
    line = run([categories(rows, labels, [[7.0], [-1.0], [math.nan], [math.inf], [1e300]], 2)])[0]
    close(floats(line.split(" | ")[1]).reshape(5, 2), np.tile([2 / 3, 1 / 3], (5, 1)), rtol=1e-14)
    with pytest.raises(IndexError):
        CategoricalNB().fit(rows, labels).predict([[7.0]])


def test_odd_items():
    """A NaN isn't above the limit. An item that a row doesn't have counts as 0."""
    rows, labels = [[1.0, 0.0], [math.nan, 1.0], [math.inf], [-math.inf, 1.0]], [0, 1, 0, 1]
    plain = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    words = f"every-yes-no 2 {to_word(1.0)} {to_word(0.0)} 0 1 2"
    first, second = run([f"{words} {matrix(some)} {counts(labels)} 0 {matrix(plain)}" for some in (rows, plain)])
    assert first == second != "none"


def test_nothing():
    good, labels = np.array([[0.0], [1.0]]), [0, 1]
    for request in (yes_no, categories):
        lines = [request(good, labels, good, 2, alpha) for alpha in (0.0, -1.0, 1e-11, math.nan, math.inf)]
        lines += [request(good, labels, good, 1), request(good, [0], good, 2), request(np.zeros((0, 1)), [], good, 2)]
        lines += [request(good, labels, good, 2, weights=weights) for weights in ([1.0], [0.0, 0.0], [1.0, -1.0], [1.0, math.nan])]
        assert run(lines) == ["none"] * len(lines)
    lines = [categories([[0.0], [bad]], labels, good, 2) for bad in (-1.0, math.nan, math.inf, 1048576.0, 1e300)]
    lines += [categories(good, labels, good, 2, least=1048577)]
    assert run(lines) == ["none"] * len(lines)
