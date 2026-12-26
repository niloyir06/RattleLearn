"""Filling, encoding, scaling and products of columns, against scikit-learn's."""

import warnings

import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    Binarizer, MaxAbsScaler, Normalizer, OneHotEncoder, OrdinalEncoder, PolynomialFeatures, RobustScaler)

from harness import close, counts, matrix, of_word, ragged, run, same_bits, to_word, vector, wild


def prepare(name, x, points, settings=(), numbers=()):
    return f"prepare {name} {counts(settings)} {vector(numbers)} {x.shape[1]} {matrix(x)} {matrix(points)}"


def read(line, count):
    words = line.split()
    width = int(words[0])
    return np.array([of_word(word) for word in words[1:]]).reshape(count, width)


def compare(name, cases, make, check, settings=(), numbers=()):
    """Fits both to the first table of each case, and compares what they make of the second."""
    requests = [prepare(name, x, points, settings, numbers) for x, points in cases]
    for (x, points), line in zip(cases, run(requests)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = make().fit(x).transform(points)
        check(read(line, len(points)), np.asarray(theirs, dtype=float))


def exact(ours, theirs):
    np.testing.assert_array_equal(ours, theirs)


def near(ours, theirs):
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-13 * (1 + np.nanmax(np.abs(theirs), initial=0)))


def tables(seed, holes=False, count=150):
    rng = np.random.default_rng(seed)
    made = []
    for index in range(count):
        height, width = int(rng.integers(1, 60)), int(rng.integers(1, 8))
        size = 10.0 ** rng.integers(-3, 4, size=width)
        x, points = rng.normal(size=(height, width)) * size, rng.normal(size=(9, width)) * size
        if index % 3 == 0:
            x, points = np.round(x / size) * 1.0, np.round(points / size)
        if holes:
            # At least one value stays in each column: scikit-learn drops a column of which nothing is known.
            gaps = rng.random(x.shape) < rng.choice([0.1, 0.5, 0.95])
            gaps[rng.integers(0, height)] = False
            x[gaps] = np.nan
            points[rng.random(points.shape) < 0.3] = np.nan
        made.append((x, points))
    return made


@pytest.mark.parametrize("name, strategy", [("mean", "mean"), ("median", "median"), ("most_common", "most_frequent")])
def test_fill(name, strategy):
    compare(name, tables(1, holes=True), lambda: SimpleImputer(strategy=strategy), near if name == "mean" else exact)


def test_fill_constant():
    make = lambda: SimpleImputer(strategy="constant", fill_value=-7.5)
    compare("constant", tables(2, holes=True), make, exact, numbers=[-7.5])


def test_fill_of_an_empty_column():
    x = np.array([[np.nan, 1.0], [np.nan, 3.0]])
    for name in ["mean", "median", "most_common"]:
        ours = read(run([prepare(name, x, x)])[0], 2)
        assert ours[:, 0].tolist() == [0.0, 0.0]


def test_robust():
    # A column without a spread keeps its scale in both.
    compare("robust", tables(3), RobustScaler, near)
    compare("robust", tables(4, holes=True), RobustScaler, near)


def test_max_abs():
    compare("max_abs", tables(5), MaxAbsScaler, exact)
    compare("max_abs", tables(6, holes=True), MaxAbsScaler, exact)


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_normalize(norm):
    cases = tables(7)
    zeros = np.zeros((3, 4))
    compare(norm, cases + [(zeros, zeros)], lambda: Normalizer(norm=norm), near)


def test_threshold():
    compare("threshold", tables(8), lambda: Binarizer(threshold=0.5), exact, numbers=[0.5])


def categories(seed, count=120):
    rng = np.random.default_rng(seed)
    made = []
    for _ in range(count):
        height, width = int(rng.integers(1, 40)), int(rng.integers(1, 6))
        values = rng.choice([-2.0, -1.0, -0.0, 0.0, 0.5, 3.0, 8.0, 1e9], size=(height + 12, width))
        made.append((values[:height], values[height:]))
    return made


def test_ordinal():
    make = lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    compare("ordinal", categories(9), make, exact)


def test_one_hot():
    make = lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    compare("one_hot", categories(10), make, exact, settings=[0])
    # With the first one dropped, an unknown value looks like the first one in both.
    make = lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first")
    compare("one_hot", categories(11), make, exact, settings=[1])


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("crosses_only", [0, 1])
def test_polynomial(degree, crosses_only):
    # scikit-learn refuses to make no columns at all.
    for bias in [0, 1] if degree else [1]:
        make = lambda: PolynomialFeatures(degree, interaction_only=bool(crosses_only), include_bias=bool(bias))
        compare("polynomial", tables(12, count=40), make, near, settings=[degree, crosses_only, bias])


def test_wild_tables_survive():
    """Rows of any length and items of any size give an answer, and never a crash."""
    rng = np.random.default_rng(13)
    requests = []
    names = ["mean", "median", "most_common", "constant", "robust", "max_abs", "l1", "l2", "max", "threshold", "ordinal", "one_hot", "polynomial"]
    for name in names:
        for _ in range(25):
            width = int(rng.integers(1, 5))
            rows = ragged(rng, wild(rng, int(rng.integers(0, 12)), width), width)
            points = ragged(rng, wild(rng, 4, width), width)
            requests.append(f"prepare {name} {counts([2, 0, 1])} {vector([0.5])} {width} {matrix(rows)} {matrix(points)}")
    assert len(run(requests)) == len(requests)
