"""Nearest neighbours, against scikit-learn's."""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from harness import close, counts, matrix, of_word, run, vector


def request(x, labels, targets, queries, classes, k, threads=1):
    return f"neighbors {threads} {classes} {k} {matrix(x)} {counts(labels)} {vector(targets)} {matrix(queries)}"


def check(x, labels, targets, queries, classes, k, line):
    words = np.array(line.split()).reshape(len(queries), classes + 2)
    shares = np.array([[of_word(word) for word in row] for row in words[:, 1:-1]])
    ours = words[:, 0].astype(int)
    theirs = KNeighborsClassifier(k, algorithm="brute").fit(x, labels)
    np.testing.assert_array_equal(shares, theirs.predict_proba(queries))
    np.testing.assert_array_equal(ours, theirs.predict(queries))
    regressor = KNeighborsRegressor(k, algorithm="brute").fit(x, targets)
    close([of_word(word) for word in words[:, -1]], regressor.predict(queries), rtol=1e-12)


@pytest.mark.parametrize("k", [1, 2, 5, 8])
def test_neighbors(k):
    rng = np.random.default_rng(30 + k)
    cases = []
    for _ in range(40):
        width, height, classes = int(rng.integers(1, 6)), int(rng.integers(12, 70)), int(rng.integers(2, 5))
        labels = np.concatenate([np.arange(classes), rng.integers(0, classes, height - classes)])
        cases.append((rng.normal(size=(height, width)), labels, rng.normal(size=height), rng.normal(size=(9, width)), classes, k))
    for case, line in zip(cases, run([request(*case) for case in cases])):
        check(*case, line)


def test_real_data():
    x, labels = datasets.load_wine(return_X_y=True)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    case = (x[::2], labels[::2], x[::2, 0], x[1::2], 3, 5)
    check(*case, run([request(*case)])[0])


def test_ties_go_to_the_first():
    """scikit-learn leaves the order of equally near samples open. Here it is a stable sort's."""
    rng = np.random.default_rng(39)
    lists = [rng.integers(0, 4, int(rng.integers(1, 30))).astype(float) for _ in range(200)]
    sizes = [int(rng.integers(1, len(xs) + 1)) for xs in lists]
    lines = run([f"nearest {k} {vector(xs)}" for k, xs in zip(sizes, lists)])
    for xs, k, line in zip(lists, sizes, lines):
        assert [int(word) for word in line.split()] == list(np.argsort(xs, kind="stable")[:k])


def test_many_points_at_once():
    """The fast way takes 128, 64 or 32 rows at a time, packed in groups of 8, and four points at a time.

    It has to agree with one point at a time, bit for bit, also where a group or the last four points aren't full."""
    rng = np.random.default_rng(40)
    pairs = []
    shapes = [(int(rng.integers(1, 7)), int(rng.choice([3, 127, 128, 129, 255, 256, 257, 300]))) for _ in range(60)]
    shapes += [(width, height) for width in (24, 25, 48, 49, 60) for height in (7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129)]
    for case, (width, height) in enumerate(shapes):
        classes, points = 3, case % 9 + 1
        # Few different values, so that many distances are equal.
        x, queries = (rng.integers(-2, 3, (rows, width)).astype(float) for rows in (height, points))
        if case % 4 == 1:
            x[rng.integers(height), rng.integers(width)] = rng.choice([np.nan, np.inf, -np.inf, 1e200])
        if case % 4 == 2:
            queries[rng.integers(points), rng.integers(width)] = rng.choice([np.nan, np.inf, 1e200])
        if case % 4 == 3:
            x, queries = (rng.normal(size=table.shape) for table in (x, queries))
        k = int(rng.choice([1, 2, 5, 20, height, height + 2]))
        rest = request(x, rng.integers(0, classes, height), rng.normal(size=height), queries, classes, k).split(" ", 1)[1]
        pairs += [f"neighbors {rest}", f"neighbors-each {rest}"]
    lines = run(pairs)
    for fast, slow in zip(lines[::2], lines[1::2]):
        assert fast == slow


@pytest.mark.parametrize("width", [20, 30, 50, 100])
def test_wide_samples(width):
    rng = np.random.default_rng(42 + width)
    cases = [(rng.normal(size=(height, width)), rng.integers(0, 3, height), rng.normal(size=height), rng.normal(size=(11, width)), 3, 5) for height in (200, 517)]
    for case, line in zip(cases, run([request(*case) for case in cases])):
        check(*case, line)


def test_threads_change_no_bit():
    """A thread needs 65,536 distances to be worth its start, so these sizes give work to 1, 2, 3 and more of them."""
    rng = np.random.default_rng(41)
    for height, points in ((1000, 60), (1000, 131), (1000, 132), (3000, 70), (2000, 200), (70000, 3), (200000, 1)):
        x, queries = rng.normal(size=(height, 2)), rng.normal(size=(points, 2))
        case = (x, rng.integers(0, 3, height), rng.normal(size=height), queries, 3, 5)
        lines = run([request(*case, threads) for threads in (0, 1, 2, 3, 4, 5, 8, 100)])
        assert len(set(lines)) == 1
        check(*case, lines[0])
