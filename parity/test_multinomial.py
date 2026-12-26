"""Logistic regression for several classes at once, against `LogisticRegression` and against the slope from its formula."""

import numpy as np
import pytest
from scipy.special import softmax
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.linear_model import LogisticRegression

from harness import counts, matrix, of_word, run, to_word


def request(rows, labels, c, tolerance, threads=1, rounds=100, classes=None):
    classes = classes or int(labels.max()) + 1
    return (f"multinomial {threads} {classes} {rows.shape[1]} {rounds} {to_word(c)} {to_word(tolerance)} "
            f"{matrix(rows)} {counts(labels)} {matrix(rows)}")


def parsed(line, classes, width):
    words = line.split()
    size = classes * (width + 1)
    return np.array([of_word(word) for word in words[:size]]).reshape(classes, width + 1), np.array([int(word) for word in words[size:]])


def slope(rows, labels, c, found):
    """The slope of the penalized loss, computed apart from the library."""
    chances = softmax(rows @ found[:, :-1].T + found[:, -1], axis=1)
    left = c * (np.eye(len(found))[labels] - chances)
    return np.hstack([left.T @ rows - found[:, :-1], left.sum(axis=0)[:, None]])


def made(seed, n, width, classes, spread=1.0):
    rng = np.random.default_rng(seed)
    rows = rng.normal(size=(n, width)) * spread
    labels = np.argmax(rows @ rng.normal(size=(width, classes)) / spread + rng.gumbel(size=(n, classes)), axis=1)
    labels[:classes] = np.arange(classes)
    return rows, labels


CASES = {
    "iris": lambda: load_iris(return_X_y=True),
    "wine": lambda: load_wine(return_X_y=True),
    "digits": lambda: load_digits(return_X_y=True),
    "three": lambda: made(0, 400, 5, 3),
    "eight": lambda: made(1, 900, 12, 8),
    "wide": lambda: made(2, 60, 150, 4),
    "large numbers": lambda: made(3, 300, 4, 3, 1e3),
    "small numbers": lambda: made(4, 300, 4, 3, 1e-3),
    "one column": lambda: made(5, 200, 1, 3),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("c", [0.01, 1.0, 100.0])
def test_like_logistic_regression(name, c):
    rows, labels = CASES[name]()
    classes = int(labels.max()) + 1
    size = max(1.0, np.abs(rows).max()) * c * len(rows)
    found, guess = parsed(run([request(rows, labels, c, 1e-11 * size, rounds=2000)])[0], classes, rows.shape[1])
    # The slope is what tells whether a fit is right.
    assert np.abs(slope(rows, labels, c, found)).max() < 2e-11 * size
    assert np.allclose(found.sum(axis=0), 0, atol=1e-6 * max(1, np.abs(found).max()))
    if name in ("three", "eight", "one column", "small numbers"):
        theirs = LogisticRegression(C=c, solver="newton-cholesky", tol=1e-12, max_iter=1000).fit(rows, labels)
        np.testing.assert_allclose(found[:, :-1], theirs.coef_, rtol=1e-5, atol=1e-6 * np.abs(theirs.coef_).max())
        middle = theirs.intercept_ - theirs.intercept_.mean()
        np.testing.assert_allclose(found[:, -1], middle, atol=1e-5 * max(1, np.abs(middle).max()))
        assert np.array_equal(guess, theirs.predict(rows))
    heights = rows @ found[:, :-1].T + found[:, -1]
    assert np.array_equal(guess, heights.argmax(axis=1))


def test_threads_change_nothing():
    rows, labels = made(6, 5000, 8, 5)
    lines = run([request(rows, labels, 1.0, 1e-6, threads) for threads in (1, 2, 3, 8)])
    assert len(set(lines)) == 1 and lines[0] != "none"


def test_refuses():
    rows, labels = made(7, 100, 3, 3)
    # No rounds, a tolerance that no floats meet, holes, and infinities.
    holes, infinite = rows.copy(), rows.copy()
    holes[3, 1], infinite[3, 1] = np.nan, np.inf
    assert run([request(rows, labels, 1.0, 1e-9, rounds=0), request(rows, labels, 1.0, 0.0), request(holes, labels, 1.0, 1e-6),
                request(infinite, labels, 1.0, 1e-6)]) == ["none"] * 4


def test_classes_without_samples():
    # A class that no sample has gets a chance that falls to 0 as its intercept does, so there is no best fit. No answer may
    # claim to be one unless its slope is as flat as asked.
    rows, labels = made(8, 100, 3, 3)
    line = run([request(rows, labels, 1.0, 1e-6, classes=5)])[0]
    if line != "none":
        found, _ = parsed(line, 5, 3)
        assert np.abs(slope(rows, labels, 1.0, found)).max() < 2e-6


def test_nothing():
    empty = np.zeros((0, 2))
    line = run([f"multinomial 1 3 2 100 {to_word(1.0)} {to_word(1e-6)} {matrix(empty)} {counts([])} {matrix(np.ones((1, 2)))}"])[0]
    found, guess = parsed(line, 3, 2)
    assert not found.any() and guess.tolist() == [0]
