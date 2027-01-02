"""Curves over more rows and over settings, against `learning_curve` and `validation_curve`."""

import math
import warnings

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_wine
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold, learning_curve, validation_curve
from sklearn.neighbors import NearestCentroid

from harness import close, counts, floats, matrix, of_word, run, to_word, vector


def splits_of(splits):
    return " ".join([str(len(splits)), *(f"{counts(train)} {counts(test)}" for train, test in splits)])


def curve(line, shape):
    """The scores on the rows that were learned, and on others, and the means of both."""
    points, means = line.split(" | ")
    points = np.array([math.nan if word == "none" else of_word(word) for word in points.split()]).reshape(*shape, 2)
    return points[..., 0], points[..., 1], floats(means).reshape(-1, 2)


def check(line, learned, tested, **how):
    ours = curve(line, learned.shape)
    close(ours[0], learned, **how)
    close(ours[1], tested, **how)
    close(ours[2], np.stack([learned.mean(axis=1), tested.mean(axis=1)], axis=1), **how)


@pytest.mark.parametrize("weighted", [False, True])
def test_ridge(weighted):
    x, y = load_diabetes(return_X_y=True)
    rng = np.random.default_rng(1)
    weights = rng.random(len(y)) * 3 if weighted else None
    more = {"params": {"sample_weight": weights}} if weighted else {}
    folds = list(KFold(5, shuffle=True, random_state=0).split(x))
    shares, alphas = np.linspace(0.05, 1.0, 6), [1e-3, 0.1, 1.0, 100.0]
    sizes, learned, tested = learning_curve(Ridge(alpha=0.1), x, y, train_sizes=shares, cv=folds, scoring="r2", **more)
    own = vector(() if weights is None else weights)
    [ours, rows, settings] = run([
        f"judge-sizes {vector(shares)} {len(folds[0][0])}",
        f"judge-rows {to_word(0.1)} {x.shape[1]} {splits_of(folds)} {counts(sizes)} {matrix(x)} {vector(y)} {own}",
        f"judge-settings {vector(alphas)} {x.shape[1]} {splits_of(folds)} {matrix(x)} {vector(y)} {own}"])
    assert [int(word) for word in ours.split()] == list(sizes)
    check(rows, learned, tested, rtol=1e-7, atol=1e-9)
    check(settings, *validation_curve(Ridge(), x, y, param_name="alpha", param_range=alphas, cv=folds, scoring="r2", **more), rtol=1e-7, atol=1e-9)


def test_classifier():
    x, y = load_wine(return_X_y=True)
    order = np.random.default_rng(2).permutation(len(y))
    x, y = x[order], y[order]
    folds = list(StratifiedKFold(4).split(x, y))
    sizes, learned, tested = learning_curve(NearestCentroid(), x, y, train_sizes=[20, 50, 133], cv=folds, scoring="accuracy")
    [line] = run([f"judge-class-rows 3 {x.shape[1]} {splits_of(folds)} {counts(sizes)} {matrix(x)} {counts(y)}"])
    check(line, learned, tested, rtol=1e-14)


def test_sizes():
    rng = np.random.default_rng(3)
    requests, wanted = [], []
    x = np.zeros((400, 1))
    for _ in range(60):
        shares, most = rng.random(int(rng.integers(1, 12))) + 1e-9, int(rng.integers(1, 200))
        shares = np.minimum(shares, 1.0) if rng.random() < 0.7 else rng.choice([0.1, 0.3, 0.7, 1.0, 1e-9], size=5)
        folds = [(np.arange(most), np.arange(most, most + 2))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sizes = learning_curve(Ridge(), x, np.arange(400.0), train_sizes=shares, cv=folds)[0]
        requests.append(f"judge-sizes {vector(shares)} {most}")
        wanted.append(list(sizes))
    assert [[int(word) for word in line.split()] for line in run(requests)] == wanted
    bad = [([0.5], 0), ([0.0], 5), ([-0.5], 5), ([1.1], 5), ([0.5, math.nan], 5), ([math.inf], 5)]
    assert run([f"judge-sizes {vector(shares)} {most}" for shares, most in bad]) == ["none"] * len(bad)
    assert run([f"judge-sizes {vector([])} 5"]) == [""]


def test_edges():
    x, y = np.arange(12.0).reshape(6, 2) ** 2, np.arange(6.0)
    folds = [([0, 1, 2, 3], [4, 5]), ([2, 3, 4, 5], [0, 1])]
    def ask(sizes, folds=folds, weights=()):
        return f"judge-rows {to_word(1.0)} 2 {splits_of(folds)} {counts(sizes)} {matrix(x)} {vector(y)} {vector(weights)}"
    [whole, more, none, nothing, odd, light] = run([ask([4]), ask([99]), ask([]), ask([3], []), ask([5], [([0, 1, 77, 2, 3], [4, 5, 99])]),
                                             ask([2, 4], weights=[0, 0, 1, 1, 1, 1])])
    # A size above that of the split takes all rows, and a place past the last row has none.
    assert whole == more
    assert none == " | "
    assert np.isnan(floats(nothing.split(" | ")[1])).all()
    assert odd.split()[:2] == whole.split()[:2]
    learned, tested, means = curve(light, (2, 2))
    # Rows that weigh nothing give no model.
    assert math.isnan(learned[0, 0]) and math.isnan(means[0, 0]) and not math.isnan(learned[1, 0])
