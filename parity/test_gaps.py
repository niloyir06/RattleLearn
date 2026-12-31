"""Missing values in trees, against those of scikit-learn, which have a rule of their own for them."""

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from harness import close, floats, matrix, run, same_bits
from test_forest import BOOSTING, FOREST, boosting_request, forest_request
from test_preparing import prepare, read


def with_gaps(rng, size, width, share):
    x = rng.normal(size=(size, width))
    x[rng.random(x.shape) < share] = np.nan
    return x


def sided(x, points):
    """What `gaps` has to make of `points`."""
    twice = [j for j in range(x.shape[1]) if np.isnan(x[:, j]).any()]
    return np.column_stack([np.where(np.isnan(points), -np.inf, points), np.where(np.isnan(points), np.inf, points)[:, twice]])


def test_the_columns():
    rng = np.random.default_rng(0)
    cases = []
    for index in range(150):
        size, width = int(rng.integers(1, 30)), int(rng.integers(1, 8))
        x, points = with_gaps(rng, size, width, rng.choice([0, 0.02, 0.4, 1])), with_gaps(rng, 6, width, 0.3)
        points[0, 0], points[1, -1] = -np.inf, np.inf
        cases.append((x, points))
    for (x, points), line in zip(cases, run([prepare("gaps", x, points) for x, points in cases])):
        same_bits(read(line, len(points)).ravel(), sided(x, points).ravel())


def test_short_long_and_no_rows():
    rows = [[1.0, np.nan], [2.0], [], [3.0, 4.0, np.nan]]
    line = run([f"prepare gaps 0 0 2 {matrix(rows)} {matrix(rows)}"])[0].split()
    assert line[0] == "3"
    same_bits(floats(" ".join(line[1:])), [1, -np.inf, np.inf, 2, 0, 0, 0, 0, 0, 3, 4, 4])
    line = run([f"prepare gaps 0 0 2 0 {matrix([[np.nan, 5.0]])}"])[0].split()
    assert line[0] == "2"
    same_bits(floats(" ".join(line[1:])), [-np.inf, 5])


@pytest.mark.parametrize("share", [0.02, 0.3, 0.8])
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_one_whole_tree_against_scikit_learn(depth, share):
    """With all features, both find the best cut among those with the missing values on either side. The weights are drawn, so that no
    two different cuts are equally good."""
    rng = np.random.default_rng([depth, int(share * 100)])
    for seed in range(12):
        x = with_gaps(rng, 250, 4, share)
        x[:, 3] = rng.normal(size=250)
        known = np.nan_to_num(x, nan=rng.normal() * 2)
        y = known[:, 0] * known[:, 1] + known[:, 3] + rng.normal(size=250)
        labels, weights = np.digitize(y, [0.0, 1.5]), rng.random(250) + 0.01
        wide = sided(x, x)
        plan = dict(FOREST, trees=1, depth=depth, tries=wide.shape[1], bins=255, bootstrap=False, seed=seed)
        lines = run([forest_request("numbers", plan, 1, wide, y, wide, 1, weights), forest_request("classes", plan, 3, wide, labels, wide, 1, weights)])
        theirs = DecisionTreeRegressor(max_depth=depth).fit(x, y, sample_weight=weights).predict(x)
        close(floats(" ".join(lines[0].split()[:250])), theirs, rtol=1e-8, atol=1e-8)
        theirs = DecisionTreeClassifier(max_depth=depth).fit(x, labels, sample_weight=weights).predict_proba(x)
        close(floats(" ".join(lines[1].split()[250:1000])), theirs.ravel(), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("share", [0.05, 0.5])
def test_boosting_against_scikit_learn(share):
    rng = np.random.default_rng(int(share * 100))
    for depth in (1, 2, 3):
        x = with_gaps(rng, 240, 3, share)
        known = np.nan_to_num(x, nan=1.0)
        y = np.sin(2 * known[:, 0]) + known[:, 1] * known[:, 2] + rng.normal(size=240)
        wide = sided(x, x)
        plan = dict(BOOSTING, rounds=6, depth=depth, tries=wide.shape[1], bins=255, least=1.0, rate=0.3)
        options = dict(max_iter=6, max_depth=depth, max_leaf_nodes=None, min_samples_leaf=1, learning_rate=0.3, early_stopping=False)
        line = run([boosting_request("numbers", plan, 1, wide, y, wide)])[0]
        theirs = HistGradientBoostingRegressor(**options).fit(x, y).predict(x)
        close(floats(" ".join(line.split()[:240])), theirs, rtol=1e-5, atol=1e-5)
