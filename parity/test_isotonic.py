"""Curves that only go up, against `sklearn.isotonic.IsotonicRegression`."""

import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.isotonic import IsotonicRegression

from harness import close, floats, run, vector


def ask(x, y, weights, points, falls=False, goes_on=True):
    return " ".join(["isotonic", str(int(falls)), str(int(goes_on)), vector(x), vector(y), vector(weights), vector(points)])


def answers(line):
    heights, levels = line.split(" | ")
    return floats(heights), floats(levels).reshape(-1, 4)


def theirs(x, y, weights, points, falls=False, goes_on=True):
    model = IsotonicRegression(increasing=not falls, out_of_bounds="clip" if goes_on else "nan")
    return model.fit(x, y, sample_weight=weights).predict(points)


def cases():
    rng = np.random.default_rng(3)
    for n in (1, 2, 3, 10, 200, 3000):
        for ties in (False, True):
            x = rng.normal(size=n)
            if ties:
                x = np.round(x, 1)
            y = x + rng.normal(size=n)
            weights = rng.integers(1, 5, size=n).astype(float)
            points = np.concatenate([x, rng.normal(size=50) * 2, x[:-1] / 2 + x[1:] / 2])
            yield x, y, weights, points
    x, y = load_diabetes(return_X_y=True)
    yield x[:, 2], y, np.ones(len(y)), np.linspace(-0.2, 0.2, 301)
    yield x[:, 1], y, np.ones(len(y)), np.linspace(-0.2, 0.2, 301)


@pytest.mark.parametrize("falls", [False, True])
@pytest.mark.parametrize("goes_on", [False, True])
def test_heights(falls, goes_on):
    asked = list(cases())
    for (x, y, weights, points), line in zip(asked, run([ask(*case, falls, goes_on) for case in asked])):
        heights, levels = answers(line)
        expected = theirs(x, y, weights, points, falls, goes_on)
        if len(set(x)) == 1 and not goes_on:
            expected[points != x[0]] = np.nan  # scikit-learn's curve through one place alone goes on forever, whatever was asked for.
        close(heights, expected, rtol=1e-9, atol=1e-9)
        steps = np.diff(levels[:, 2])
        assert np.all(steps < 0) if falls else np.all(steps > 0)
        assert np.all(levels[1:, 0] > levels[:-1, 1])
        np.testing.assert_allclose(levels[:, 3].sum(), weights.sum(), rtol=1e-12)


def test_rows_without_weight_do_not_count():
    rng = np.random.default_rng(8)
    x, y = rng.normal(size=60), rng.normal(size=60)
    weights = rng.integers(0, 3, size=60).astype(float)
    kept = weights > 0
    points = np.linspace(-3, 3, 101)
    ours = [answers(line)[0] for line in run([ask(x, y, weights, points), ask(x[kept], y[kept], weights[kept], points)])]
    np.testing.assert_array_equal(ours[0], ours[1])
    close(ours[0], theirs(x, y, weights, points), rtol=1e-9, atol=1e-9)


def test_edges():
    lines = run([
        ask([], [], [], [1.0]),
        ask([1.0, np.nan], [1.0, 2.0], [1.0, 1.0], [1.0]),
        ask([1.0, np.inf], [1.0, 2.0], [1.0, 1.0], [1.0]),
        ask([1.0, 2.0], [1.0, np.nan], [1.0, 1.0], [1.0]),
        ask([1.0, 2.0], [1.0, 2.0], [1.0], [1.0]),
        ask([1.0, 2.0], [1.0, 2.0], [1.0, -1.0], [1.0]),
        ask([1.0, 2.0], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [1.0]),
        ask([1.0, 2.0], [1.0, 2.0], [0.0, 0.0], [1.0]),
    ])
    assert lines[:7] == ["none"] * 7
    assert lines[7] == "none" or np.isnan(answers(lines[7])[0][0])
    # Both zeros are the same place, a NaN has no height, and beyond the ends it depends.
    heights = answers(run([ask([-0.0, 0.0, 1.0], [1.0, 3.0, 5.0], [1.0] * 3, [0.0, -0.0, 0.5, np.nan, -np.inf, np.inf])])[0])[0]
    np.testing.assert_array_equal(heights, [2.0, 2.0, 3.5, np.nan, 2.0, 5.0])
    heights = answers(run([ask([0.0, 1.0], [1.0, 5.0], [1.0] * 2, [0.0, 1.0, -1.0, 2.0], goes_on=False)])[0])[0]
    np.testing.assert_array_equal(heights, [1.0, 5.0, np.nan, np.nan])
