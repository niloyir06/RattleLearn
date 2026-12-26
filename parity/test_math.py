"""The crate `math`, against plain loops to the bit, and against NumPy and scikit-learn within a tolerance."""

import numpy as np
import pytest
from sklearn.metrics.pairwise import euclidean_distances

from harness import SPECIAL, close, floats, matrix, plain_distance, plain_dot, plain_moments, run, same_bits, vector, vectors

np.seterr(all="ignore")


def ask(name, *columns):
    return [floats(line)[0] for line in run([" ".join([name, *map(vector, row)]) for row in zip(*columns)])]


def plain_sum(xs):
    total = 0.0
    for x in xs:
        total += float(x)
    return total


def test_sum_to_the_bit():
    xs = vectors(1)
    same_bits(ask("sum", xs), [plain_sum(x) for x in xs])


@pytest.mark.parametrize("name, plain", [("dot", plain_dot), ("squared_distance", plain_distance)])
def test_pairs_to_the_bit(name, plain):
    """The two lengths mostly differ."""
    xs, ys = vectors(2), vectors(3)
    same_bits(ask(name, xs, ys), [plain(x, y) for x, y in zip(xs, ys)])


def test_products_around_each_vector():
    """A product takes 8 items at a time, and adds up what is left one by one. So each length next to a multiple of 8 counts."""
    rng = np.random.default_rng(14)
    pairs = [(rng.normal(size=n + more) * 10.0 ** rng.integers(-3, 4, n + more), rng.normal(size=n)) for n in range(35) for more in (0, 1, 9)]
    pairs += [(y, x) for x, y in pairs]
    xs, ys = zip(*pairs)
    same_bits(ask("dot", xs, ys), [plain_dot(x, y) for x, y in pairs])
    same_bits(ask("squared_distance", xs, ys), [plain_distance(x, y) for x, y in pairs])


def test_against_numpy_and_sklearn():
    rng = np.random.default_rng(4)
    pairs = [(rng.normal(size=n), rng.normal(size=n)) for n in rng.integers(1, 300, size=200)]
    xs, ys = zip(*pairs)
    close(ask("sum", xs), [x.sum() for x in xs], atol=1e-11)
    close(ask("dot", xs, ys), [x @ y for x, y in pairs], atol=1e-11)
    close(ask("squared_distance", xs, ys), [euclidean_distances([x], [y], squared=True)[0, 0] for x, y in pairs])


@pytest.mark.parametrize("name, place", [("mean", 0), ("variance", 1)])
def test_moments_to_the_bit(name, place):
    xs = vectors(5)
    same_bits(ask(name, xs), [plain_moments(x)[place] for x in xs])


def test_moments_against_numpy():
    rng = np.random.default_rng(6)
    xs = [rng.normal(loc=3, size=n) for n in rng.integers(1, 400, size=200)]
    close(ask("mean", xs), [x.mean() for x in xs])
    close(ask("variance", xs), [x.var() for x in xs])


def test_extremes_ignore_nan():
    xs = vectors(7)
    numbers = [x[~np.isnan(x)] for x in xs]
    np.testing.assert_array_equal(ask("minimum", xs), [min(x, default=np.inf) for x in numbers])
    np.testing.assert_array_equal(ask("maximum", xs), [max(x, default=-np.inf) for x in numbers])


def test_places_of_extremes():
    """With ties, both take the first."""
    rng = np.random.default_rng(8)
    xs = [rng.integers(0, 6, size=n).astype(float) for n in rng.integers(1, 30, size=300)]
    xs += [x for x in vectors(9) if len(x) and not np.isnan(x).any()]
    for name, theirs in [("argmin", np.argmin), ("argmax", np.argmax)]:
        assert [int(line) for line in run([f"{name} {vector(x)}" for x in xs])] == [int(theirs(x)) for x in xs]
    assert run(["argmin 0", "argmax 0"]) == ["0", "0"]


def test_column_of_ragged_rows():
    rows = [[1.0, 2.0], [], [3.0], [4.0, 5.0, 6.0]]
    lines = run([f"column {j} {matrix(rows)}" for j in range(4)])
    assert [list(floats(line)) for line in lines] == [[1, 0, 3, 4], [2, 0, 0, 5], [0, 0, 0, 6], [0, 0, 0, 0]]


def test_exp_and_ln_are_within_one_step():
    """Each is one of the two floats around the real value, so it is within a step of a good library's."""
    rng = np.random.default_rng(13)
    for name, theirs, x in [
        ("exp", np.exp, np.concatenate([rng.uniform(-745, 709, 3000), rng.normal(size=3000), SPECIAL])),
        ("ln", np.log, np.concatenate([10.0 ** rng.uniform(-307, 308, 3000), rng.uniform(0.5, 2, 3000), SPECIAL])),
    ]:
        ours, expected = floats(run([f"{name} {vector(x)}"])[0]), theirs(x)
        np.testing.assert_array_equal(np.isnan(ours), np.isnan(expected))
        steps = np.abs(ours - expected) / np.spacing(np.abs(np.where(np.isfinite(expected), expected, 1)))
        finite = np.isfinite(expected)
        assert steps[finite].max() <= 2, x[finite][steps[finite].argmax()]
        np.testing.assert_array_equal(ours[~finite], expected[~finite])
