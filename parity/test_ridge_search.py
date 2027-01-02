"""A ridge regression that finds its penalty by itself, against `RidgeCV`."""

import math

import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, RidgeCV

from harness import close, floats, matrix, of_word, run, to_word, vector


def search(rows, targets, alphas=(0.1, 1.0, 10.0), weights=(), points=None, threads=1, tolerance=1e-9, width=None):
    width = np.shape(rows)[1] if width is None else width
    points = rows if points is None else points
    return (f"judge-ridge {vector(alphas)} {to_word(tolerance)} {threads} {width} {matrix(rows)} {vector(targets)} {vector(weights)} "
            f"{matrix(points)}")


def check(line, x, y, alphas, weights, points, rtol=1e-8):
    theirs = RidgeCV(alphas=alphas, store_cv_results=True).fit(x, y, weights)
    alpha, errors, line_, answers = line.split(" | ")
    assert of_word(alpha) == theirs.alpha_
    close(floats(errors), theirs.cv_results_.mean(axis=0), rtol=rtol)
    close(min(floats(errors)), -theirs.best_score_, rtol=rtol)
    close(floats(line_), [*theirs.coef_, theirs.intercept_], rtol=rtol, atol=rtol)
    close(floats(answers), theirs.predict(points), rtol=rtol, atol=rtol)


@pytest.mark.parametrize("wide", [False, True])
def test_random(wide):
    rng = np.random.default_rng(int(wide))
    requests, cases = [], []
    for round in range(80):
        size, width = int(rng.integers(2, 25 if wide else 120)), int(rng.integers(20, 40) if wide else rng.integers(1, 12))
        x = rng.normal(size=(size, width)) + rng.normal(size=width)
        y = x @ rng.normal(size=width) + rng.normal(size=size) * 3 + 5
        alphas = list(10.0 ** rng.uniform(-1, 3, size=int(rng.integers(1, 7))))
        weights = rng.choice([0.0, 0.5, 1.0, 3.0], size=size) if round % 2 else None
        if weights is not None:
            weights[:2] = 1.0
        points = rng.normal(size=(5, width))
        requests.append(search(x, y, alphas, () if weights is None else weights, points))
        cases.append((x, y, alphas, weights, points))
    for line, case in zip(run(requests), cases):
        check(line, *case, rtol=1e-7)


@pytest.mark.parametrize("threads", [1, 3])
def test_diabetes(threads):
    x, y = load_diabetes(return_X_y=True)
    alphas = np.logspace(-4, 2, 15)
    weights = np.random.default_rng(0).random(len(y))
    [plain, weighted] = run([search(x, y, alphas, threads=threads), search(x, y, alphas, weights, threads=threads)])
    check(plain, x, y, alphas, None, x)
    check(weighted, x, y, alphas, weights, x)


def test_one_by_one():
    """The errors are those of models that each really learned from all rows but one."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(30, 4))
    y = x @ [1.0, -2.0, 0.5, 0.0] + rng.normal(size=30)
    [line] = run([search(x, y, [0.5, 5.0])])
    for alpha, error in zip([0.5, 5.0], floats(line.split(" | ")[1])):
        misses = [y[i] - Ridge(alpha=alpha).fit(np.delete(x, i, 0), np.delete(y, i)).predict(x[i : i + 1])[0] for i in range(30)]
        close(error, np.mean(np.square(misses)), rtol=1e-10)


def test_odd_penalties():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(40, 3)), rng.normal(size=40)
    [zero, some, all_bad, empty, same] = run([
        search(x, y, [0.0]), search(x, y, [-1.0, math.nan, 2.0, math.inf]), search(x, y, [-1.0, math.nan]), search(x, y, []),
        search(np.ones((5, 2)), np.arange(5.0), [1.0, 2.0])])
    # A penalty of 0 is a linear regression, which scikit-learn refuses here.
    misses = [y[i] - Ridge(alpha=0).fit(np.delete(x, i, 0), np.delete(y, i)).predict(x[i : i + 1])[0] for i in range(40)]
    close(floats(zero.split(" | ")[1]), [np.mean(np.square(misses))], rtol=1e-10)
    assert of_word(some.split(" | ")[0]) == 2.0
    assert [math.isnan(error) for error in floats(some.split(" | ")[1])] == [True, True, False, True]
    assert (all_bad, empty) == ("none", "none")
    # Of two that are as good, the first is taken.
    assert of_word(same.split(" | ")[0]) == 1.0


def test_bad_input():
    x, y = np.arange(6.0).reshape(3, 2), np.arange(3.0)
    bad = x.copy()
    bad[1, 1] = math.nan
    lines = [search(np.zeros((0, 2)), []), search(x, y[:2]), search(x[:2], y), search(bad, y), search(x, [0.0, 1.0, math.inf]),
             search(x, y, weights=[1.0]), search(x, y, weights=[0.0, 0.0, 0.0]), search(x, y, weights=[1.0, -1.0, 1.0]),
             search(x[:1], y[:1])]
    assert run(lines) == ["none"] * len(lines)
    # Ragged rows: what a row lacks is 0.
    [ragged, full] = run([search([[1.0], [2.0, 3.0], [4.0, 5.0, 6.0]], y, width=2, points=x),
                          search([[1.0, 0.0], [2.0, 3.0], [4.0, 5.0]], y, width=2, points=x)])
    assert ragged == full
