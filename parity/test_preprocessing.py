"""The scalers, against scikit-learn's."""

import warnings

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from harness import cells, close, floats, matrix, plain_moments, ragged, run, same_bits, to_word, wild


def tables():
    rng = np.random.default_rng(10)
    made = []
    for _ in range(120):
        height, width = int(rng.integers(1, 40)), int(rng.integers(1, 8))
        x = rng.normal(size=(height, width)) * 10.0 ** rng.integers(-5, 6, size=width) + rng.normal(size=width) * 10
        for j in range(width):
            if rng.random() < 0.2:
                x[:, j] = rng.choice([0.0, 1.0, -7.5, 0.1, 1e8, 1e-9])
        made.append(x)
    return made


def split(line, x):
    values = floats(line)
    height, width = x.shape
    first, second, rest = values[:width], values[width:2 * width], values[2 * width:]
    there, back = rest[: height * width], rest[height * width:]
    return first, second, there.reshape(x.shape), back.reshape(x.shape)


def test_standard_scaler():
    xs = tables()
    for x, line in zip(xs, run([f"standard_scaler {x.shape[1]} {matrix(x)}" for x in xs])):
        means, scales, there, back = split(line, x)
        theirs = StandardScaler().fit(x)
        close(means, theirs.mean_, rtol=1e-10)
        close(scales, theirs.scale_, rtol=1e-8)
        # A column's rounding errors are as large as its mean, over its scale.
        slack = 1e-10 * (1 + np.abs(theirs.mean_) / theirs.scale_)
        assert (np.abs(there - theirs.transform(x)) <= slack + 1e-8 * np.abs(there)).all()
        close(back, x, rtol=1e-9, atol=1e-9 * (1 + np.abs(x).max()))


@pytest.mark.parametrize("low, high", [(0.0, 1.0), (-1.0, 1.0), (5.0, 5.5)])
def test_min_max_scaler(low, high):
    xs = tables()
    requests = [f"min_max_scaler {x.shape[1]} {to_word(low)} {to_word(high)} {matrix(x)}" for x in xs]
    for x, line in zip(xs, run(requests)):
        scales, offsets, there, back = split(line, x)
        theirs = MinMaxScaler((low, high)).fit(x)
        # The same operations in the same order, so this one is exact.
        np.testing.assert_array_equal(scales, theirs.scale_)
        np.testing.assert_array_equal(offsets, theirs.min_)
        np.testing.assert_array_equal(there, theirs.transform(x))
        close(back, theirs.inverse_transform(there), rtol=1e-12)


def test_awkward_tables_survive():
    """Nothing here may crash: no rows, no columns, ragged rows, and NaNs."""
    rows = [[1.0, np.nan], [], [np.inf], [-np.inf, 2.0, 3.0]]
    lines = run([f"standard_scaler 2 {matrix(rows)}", "standard_scaler 0 0", "standard_scaler 3 0",
                 f"min_max_scaler 2 {to_word(0)} {to_word(1)} {matrix(rows)}", f"standard_scaler 9 {matrix(rows)}"])
    assert len(floats(lines[0])) == 2 * 2 + 2 * 6
    assert len(floats(lines[2])) == 6 and np.isnan(floats(lines[2])[:3]).all()


def test_nan_is_ignored_by_min_max():
    x = np.array([[1.0, 5.0], [np.nan, 7.0], [3.0, np.nan]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = MinMaxScaler().fit(x)
    scales, offsets, there, _ = split(run([f"min_max_scaler 2 {to_word(0)} {to_word(1)} {matrix(x)}"])[0], x)
    np.testing.assert_array_equal(scales, theirs.scale_)
    np.testing.assert_array_equal(there, theirs.transform(x))


def test_the_scaler_is_its_definition_to_the_bit():
    """The fast way adds all columns in one pass. Each has to come out as it does alone, also for ragged rows and NaNs."""
    rng = np.random.default_rng(12)
    cases = []
    for _ in range(150):
        height, width = int(rng.choice([1, 2, 3, 7, 40])), int(rng.integers(1, 20))
        cases.append((ragged(rng, wild(rng, height, width), width), width))
    for (rows, width), line in zip(cases, run([f"standard_scaler {width} {matrix(rows)}" for rows, width in cases])):
        values = floats(line)
        means, variances = zip(*(plain_moments(cells(rows, j)) for j in range(width)))
        same_bits(values[:width], means)
        with np.errstate(all="ignore"):
            means, variances = np.array(means), np.array(variances)
            size, epsilon = float(len(rows)), 2.0**-52
            error = size * means * epsilon
            scales = np.where(variances <= size * epsilon * variances + error * error, 1.0, np.sqrt(variances))
            same_bits(values[width : 2 * width], scales)
            at = 2 * width
            for row in rows:
                row = np.array(row)
                there = [(x - (means[j] if j < width else 0.0)) / (scales[j] if j < width else 0.0) for j, x in enumerate(row)]
                same_bits(values[at : at + len(row)], there)
                at += len(row)
