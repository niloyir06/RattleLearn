"""The class with the nearest center, against `NearestCentroid`."""

import math
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.neighbors import NearestCentroid

from harness import close, counts, floats, matrix, run, to_word

DATA = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


def center(rows, labels, points, classes, shrink=0.0, threads=1, width=None):
    width = np.shape(rows)[1] if width is None else width
    return f"every-center {classes} {to_word(shrink)} {threads} {width} {matrix(rows)} {counts(labels)} {matrix(points)}"


def cloud(rows, labels, points, classes, shrink=0.0, even=True, threads=1, width=None):
    width = np.shape(rows)[1] if width is None else width
    return f"every-cloud {classes} {to_word(shrink)} {int(even)} {threads} {width} {matrix(rows)} {counts(labels)} {matrix(points)}"


def fitted(rows, labels, shrink, priors="uniform"):
    with warnings.catch_warnings():  # Of columns that don't vary.
        warnings.simplefilter("ignore")
        return NearestCentroid(shrink_threshold=shrink or None, priors=priors).fit(rows, labels)


def check(lines, rows, labels, points, classes, shrink, rtol):
    model, by_share = fitted(rows, labels, shrink), fitted(rows, labels, shrink, "empirical")
    found, centers = lines[0].split(" | ")
    centers = floats(centers).reshape(classes, np.shape(rows)[1])
    close(centers[model.classes_], model.centroids_, rtol=rtol, atol=rtol * np.abs(rows).max())
    assert np.isinf(np.delete(centers, model.classes_, axis=0)).all()  # scikit-learn doesn't know of absent classes.
    assert list(map(int, found.split())) == list(model.predict(points))
    for line, other in ((lines[1], model), (lines[2], by_share)):
        answers, chances = line.split(" | ")
        expected = np.zeros((len(points), classes))
        expected[:, model.classes_] = other.predict_proba(points)
        close(floats(chances).reshape(expected.shape), expected, rtol=rtol, atol=rtol)
        assert list(map(int, answers.split())) == list(expected.argmax(axis=1))


@pytest.mark.parametrize("name", DATA)
@pytest.mark.parametrize("threads", [1, 3])
def test_real(name, threads):
    x, y = DATA[name](return_X_y=True)
    if name == "digits":  # With columns that don't vary within the classes, scikit-learn shrinks NaNs.
        x = x[:, x.std(axis=0) > 0]
    for shrink in (0.0, 0.3, 2.0):
        lines = run([center(x, y, x, max(y) + 1, shrink, threads)] + [cloud(x, y, x, max(y) + 1, shrink, even, threads) for even in (True, False)])
        check(lines, x, y, x, max(y) + 1, shrink, 1e-8)


def test_random():
    rng = np.random.default_rng(1)
    requests, cases = [], []
    for _ in range(100):
        classes, width = int(rng.integers(2, 6)), int(rng.integers(1, 7))
        size = int(rng.integers(classes + 3, 60))
        rows, labels = rng.normal(size=(size, width)) * 10.0 ** rng.integers(-3, 4), rng.integers(0, classes, size=size)
        labels[:2] = [0, classes - 1]
        points, shrink = rng.normal(size=(9, width)) * np.abs(rows).max(), float(rng.choice([0.0, 0.1, 1.0, 5.0]))
        requests += [center(rows, labels, points, classes, shrink)] + [cloud(rows, labels, points, classes, shrink, even) for even in (True, False)]
        cases.append((rows, labels, points, classes, shrink))
    lines = run(requests)
    for i, case in enumerate(cases):
        check(lines[3 * i:3 * i + 3], *case, 1e-8)


def test_odd_data():
    rows = np.array([[1.0, 0.1], [2.0, 0.1], [7.0, 0.1], [9.0, 0.1]])
    labels = [0, 0, 2, 2]
    lines = run([center(rows, labels, rows, 3, 0.5), cloud(rows, labels, rows, 3, 0.5)])  # A constant column.
    assert lines[0].startswith("0 0 2 2 |") and lines[1].startswith("0 0 2 2 |")
    assert run([center([[1.0], [3.0]], [0, 1], [[1.5], [2.5]], 2)])[0].startswith("0 1 |")  # As many rows as classes.
    assert run([center([[1.0], [3.0]], [1, 1], [[1.5], [9.0]], 2, 1.0)])[0].startswith("1 1 |")  # A single class.
    assert run([center([[1.0, 2.0], [3.0]], [0, 1], [[1.0, 2.0], [3.0]], 2, width=2)])[0].startswith("0 1 |")  # A missing item is 0.


def test_nothing():
    good, labels = np.array([[0.0], [1.0]]), [0, 1]
    for request in (center, cloud):
        lines = [request(good, labels, good, 2, shrink) for shrink in (-0.1, math.nan, math.inf)]
        lines += [request([[0.0], [bad]], labels, good, 2) for bad in (math.nan, math.inf, -math.inf)] + [request([[1e200], [-1e200], [0.0]], [0, 0, 1], good, 2)]
        lines += [request(good, labels, good, 1), request(good, [0], good, 2), request(np.zeros((0, 1)), [], good, 2), request(np.zeros((2, 0)), labels, good, 2)]
        assert run(lines) == ["none"] * len(lines)
