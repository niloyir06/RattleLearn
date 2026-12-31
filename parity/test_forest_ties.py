"""Forests whose cuts tie: which feature wins has to be random, as in scikit-learn, even if all of them are tried."""

import itertools
import math

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from harness import floats, run
from test_extra_trees import their_trees
from test_forest import FOREST, forest_request

COUNT = 2000


def both(x, y, labels, points, tries, depth, bootstrap):
    """How far the averages of many trees are from those of scikit-learn, as a multiple of the error that both have by chance, and
    how much single trees differ."""
    size, classes = len(points), int(max(labels)) + 1
    options = dict(max_features=min(tries, x.shape[1]), max_depth=depth, bootstrap=bootstrap)
    plan = dict(FOREST, trees=COUNT, depth=depth, tries=tries, bins=255, bootstrap=bootstrap, seed=9)
    lines = run([forest_request("numbers", plan, 1, x, y, points, 8), forest_request("classes", plan, classes, x, labels, points, 8)])
    numbers = their_trees(DecisionTreeRegressor, COUNT, x, y, None, options, lambda tree: tree.predict(points))
    ours = floats(" ".join(lines[0].split()[:size]))
    off = [(np.abs(ours - numbers.mean(axis=0)) / (numbers.std(axis=0) * math.sqrt(2 / COUNT) + 1e-9)).max()]
    shares = their_trees(DecisionTreeClassifier, COUNT, x, labels, None, options, lambda tree: tree.predict_proba(points))
    ours = floats(" ".join(lines[1].split()[size : size + size * classes])).reshape(size, classes)
    off.append((np.abs(ours - shares.mean(axis=0)) / (shares.std(axis=0) * math.sqrt(2 / COUNT) + 1e-3)).max())
    return max(off), min(numbers.std(axis=0).max(), shares.std(axis=0).max())


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("tries, depth", [(1, 2), (2, 2), (5, 1), (5, 2), (5, 3), (100, 2)])
def test_equal_features_win_equally_often(tries, depth, bootstrap):
    """All rows of four features of two values, and an answer that treats these alike. One of them comes twice, so it wins twice as
    often. The answers are whole and their mean is 0, so that no rounding chooses."""
    cube = np.array(list(itertools.product([0.0, 1.0], repeat=4)))
    x = np.column_stack([cube, cube[:, 0]])
    y = np.array([3.0, -2.0, 1.0, 3.0, -7.0])[cube.sum(axis=1).astype(int)]
    y[0] -= y.sum()
    off, spread = both(x, y, (y > 0).astype(int), x, tries, depth, bootstrap)
    assert off < 5
    assert spread > 0.1


@pytest.mark.parametrize("tries, depth", [(1, 3), (3, 4), (6, 3), (6, 30)])
def test_ordinary_features(tries, depth):
    """Only at the rows themselves. Between them, a cut of this library lies between two bins, and not between two rows of its node."""
    rng = np.random.default_rng(4)
    first = rng.normal(size=60)
    x = np.column_stack([first, rng.integers(0, 2, 60), np.full(60, 3.0), first**3, rng.integers(0, 5, 60), -first])
    y = np.round(3 * np.sin(2 * first) + 2 * x[:, 1] + rng.normal(size=60))
    y[0] -= y.sum()
    assert both(x, y, np.digitize(y, [0.0, 2.0]), x, tries, depth, False)[0] < 5
