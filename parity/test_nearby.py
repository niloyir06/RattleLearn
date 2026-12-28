"""The search for nearest neighbours that uses a tree, against scikit-learn's and against a comparison with every row."""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors

from harness import close, counts, matrix, of_word, run, vector

ENOUGH = 10**12


def by_definition(x, queries, k):
    """The first `k` of a stable sort by distance, so that of equally near rows the first comes first."""
    return np.array([np.argsort(((x - query) ** 2).sum(axis=1), kind="stable")[:k] for query in queries])


def search(cases, left=ENOUGH, threads=1):
    """The places that the tree finds for each case (rows, points, k), or None where it gives up."""
    lines = run([f"tree-nearest {k} {left} {threads} {matrix(x)} {matrix(queries)}" for x, queries, k in cases])
    return [
        None if line in ("gave up", "no tree") else np.array(line.split(), dtype=int).reshape(len(queries), k)
        for line, (_, queries, k) in zip(lines, cases)
    ]


def neighbors(x, labels, targets, queries, classes, k, threads=1, name="neighbors"):
    return f"{name} {threads} {classes} {k} {matrix(x)} {counts(labels)} {vector(targets)} {matrix(queries)}"


def is_worth_it(x, queries, k):
    return run([f"tree-worth {k} {matrix(x)} {matrix(queries)}"])[0] == "true"


def hidden(rng, height, width, few=2):
    """Rows of many columns that depend on a few numbers only."""
    return rng.normal(size=(height, few)) @ rng.normal(size=(few, width))


@pytest.mark.parametrize("k", [1, 2, 5, 17])
def test_tree_finds_the_nearest(k):
    rng = np.random.default_rng(700 + k)
    cases = []
    for _ in range(50):
        width, height = int(rng.integers(1, 9)), int(rng.integers(k, 700))
        # Some points lie far outside of the rows.
        cases.append((rng.normal(size=(height, width)), rng.normal(size=(12, width)) * rng.choice([0.1, 1, 30]), k))
    for (x, queries, k), found in zip(cases, search(cases)):
        np.testing.assert_array_equal(found, NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(x).kneighbors(queries)[1])


def test_trees_of_several_threads():
    rng = np.random.default_rng(712)
    cases = [(rng.normal(size=(9000, 3)), rng.normal(size=(30, 3)) * 2, 5), (rng.integers(0, 12, (20000, 2)).astype(float), rng.normal(size=(30, 2)) * 6 + 6, 40)]
    for threads in (1, 2, 3, 4, 9):
        for (x, queries, k), found in zip(cases, search(cases, threads=threads)):
            np.testing.assert_array_equal(found, by_definition(x, queries, k))


def test_ties_go_to_the_first():
    """On a grid many rows are equally near or equal. scikit-learn leaves their order open, here it is the rows' order."""
    rng = np.random.default_rng(710)
    cases = []
    for _ in range(150):
        width, height, most = int(rng.integers(1, 5)), int(rng.integers(1, 500)), int(rng.integers(1, 6))
        x = rng.integers(0, most, (height, width)).astype(float)
        queries = rng.integers(-1, most + 1, (15, width)) / rng.choice([1, 2])
        cases.append((x, queries, int(rng.integers(1, min(height, 60) + 1))))
    for (x, queries, k), found in zip(cases, search(cases)):
        np.testing.assert_array_equal(found, by_definition(x, queries, k))


def test_all_rows_equal_or_all_wanted():
    rng = np.random.default_rng(711)
    same = np.ones((300, 3))
    x = rng.normal(size=(200, 2))
    cases = [(same, np.zeros((2, 3)), 7), (same, same[:1], 300), (x, x[:20], 200), (x[:1], x[:3], 1), (-0.0 * x, 0 * x[:3], 9)]
    for (rows, queries, k), found in zip(cases, search(cases)):
        np.testing.assert_array_equal(found, by_definition(rows, queries, k))


def test_tree_gives_up():
    """It has to say so, and must not give a wrong answer, when there are too few rows, or a number is of no use."""
    rng = np.random.default_rng(712)
    x, queries = rng.normal(size=(100, 2)), rng.normal(size=(5, 2))
    wide = [*queries[:4], np.zeros(3)]
    huge = np.vstack([queries, [[1e200, 0]]])
    cases = [(x, queries, 0), (x, queries, 101), (x, wide, 3), (x, huge, 3)]
    cases += [(x, np.vstack([queries, [[value, 0]]]), 3) for value in (np.nan, np.inf, -np.inf)]
    cases += [([*x, np.zeros(3)], queries, 3)] + [(np.vstack([x, [[0, value]]]), queries, 3) for value in (np.nan, np.inf)]
    assert run([f"tree-nearest {k} {ENOUGH} 1 {matrix(a)} {matrix(b)}" for a, b, k in cases[:7]]) == ["gave up"] * 7
    assert all(found is None for found in search(cases))


def test_groups_that_may_be_compared():
    """With too small a limit it gives up. With any limit that is enough the answer is the same."""
    rng = np.random.default_rng(713)
    x, queries = rng.normal(size=(3000, 3)), rng.normal(size=(10, 3))
    expected = by_definition(x, queries, 4)
    found = [search([(x, queries, 4)], left)[0] for left in (0, 1, 10, 50, 100, 200, 400, 800, 1600, 3750, 8000)]
    assert found[0] is None and found[1] is None and found[-1] is not None
    done = [some is not None for some in found]
    assert done == sorted(done)
    for some in found:
        if some is not None:
            np.testing.assert_array_equal(some, expected)


@pytest.mark.parametrize("kind", ["normal", "grid", "hidden", "clusters", "sorted"])
def test_models_with_the_tree(kind):
    """Classes, shares and means with the tree, against scikit-learn's and, to the bit, against one point at a time."""
    rng = np.random.default_rng(720)
    height, points, k = 11000, 210, 5
    if kind == "normal":
        x, queries = rng.normal(size=(height, 3)), rng.normal(size=(points, 3))
    elif kind == "grid":
        x, queries = rng.integers(0, 30, (height, 2)).astype(float), rng.integers(0, 60, (points, 2)) / 2
    elif kind == "hidden":
        both = hidden(rng, height + points, 25)
        x, queries = both[:height], both[height:]
    elif kind == "clusters":
        centers = rng.normal(size=(12, 6)) * 20
        x, queries = (centers[rng.integers(0, 12, n)] + rng.normal(size=(n, 6)) * 0.1 for n in (height, points))
    else:
        x, queries = np.sort(rng.normal(size=(height, 1)), axis=0), rng.normal(size=(points, 1))
    assert is_worth_it(x, queries, k)
    labels, targets = rng.integers(0, 3, height), rng.normal(size=height)
    fast, slow = run([neighbors(x, labels, targets, queries, 3, k, name=name) for name in ("neighbors", "neighbors-each")])
    assert fast == slow
    if kind != "grid":
        words = np.array(fast.split()).reshape(points, 5)
        theirs = KNeighborsClassifier(k, algorithm="kd_tree").fit(x, labels)
        shares = np.array([[of_word(word) for word in row] for row in words[:, 1:-1]])
        np.testing.assert_array_equal(shares, theirs.predict_proba(queries))
        np.testing.assert_array_equal(words[:, 0].astype(int), theirs.predict(queries))
        close([of_word(word) for word in words[:, -1]], KNeighborsRegressor(k).fit(x, targets).predict(queries), rtol=1e-12)


def test_when_the_tree_is_used():
    rng = np.random.default_rng(721)
    x, queries = rng.normal(size=(11000, 2)), rng.normal(size=(1700, 2))
    assert is_worth_it(x, queries, 5) and is_worth_it(x, queries[:150], 5)
    # Too few points, too few rows, too many columns, and more neighbours than rows.
    assert not is_worth_it(x, queries[:149], 5)
    assert not is_worth_it(x[:300], queries, 5)
    assert not is_worth_it(rng.normal(size=(11000, 30)), rng.normal(size=(210, 30)), 5)
    assert not is_worth_it(x, queries, 0) and not is_worth_it(x, queries, 20000)


def test_threads_change_no_bit():
    rng = np.random.default_rng(722)
    x, queries = rng.integers(0, 40, (6000, 2)).astype(float), rng.normal(size=(1650, 2)) * 10 + 20
    assert is_worth_it(x, queries, 5)
    labels, targets = rng.integers(0, 3, len(x)), rng.normal(size=len(x))
    lines = run([neighbors(x, labels, targets, queries, 3, 5, threads) for threads in (0, 1, 2, 3, 7, 8, 100)])
    assert len(set(lines)) == 1
    assert run([neighbors(x, labels, targets, queries, 3, 5, name="neighbors-each")])[0] == lines[0]


def test_large_tables_get_a_second_trial():
    """With 8 columns, a small part of the rows says that a tree doesn't pay, but with more rows it does."""
    rng = np.random.default_rng(725)
    x, queries = rng.normal(size=(66000, 7)), rng.normal(size=(160, 7))
    assert is_worth_it(x, queries, 3)
    assert not is_worth_it(x[:32767], np.tile(queries, (2, 1)), 3)
    labels, targets = rng.integers(0, 3, len(x)), rng.normal(size=len(x))
    fast, shared, slow = run([neighbors(x, labels, targets, queries, 3, 3, threads, name) for threads, name in ((1, "neighbors"), (4, "neighbors"), (4, "neighbors-each"))])
    assert fast == shared == slow
    theirs = KNeighborsClassifier(3, algorithm="kd_tree").fit(x, labels).predict(queries)
    np.testing.assert_array_equal(np.array(fast.split()).reshape(len(queries), 5)[:, 0].astype(int), theirs)


def test_misleading_trial():
    """The trial sees a part of the rows and of the points only. Whatever it misses, the answer has to stay right."""
    rng = np.random.default_rng(723)
    x, queries = rng.normal(size=(11264, 12)), rng.normal(size=(216, 12))
    # Every 12th row and every 27th point lie on a line, and those are what the trial sees.
    x[::12], queries[::27] = (np.outer(rng.normal(size=n), np.ones(12)) for n in (len(x[::12]), 8))
    assert is_worth_it(x, queries, 3)
    assert search([(x, queries, 3)], len(queries) * (len(x) // 64))[0] is None
    odd = [x.copy() for _ in range(3)]
    for table, value in zip(odd, (np.nan, np.inf, 1e200)):
        table[5, 5] = value
    labels, targets = rng.integers(0, 3, len(x)), rng.normal(size=len(x))
    lines = run([neighbors(rows, labels, targets, queries, 3, 3, name=name) for rows in [x, *odd] for name in ("neighbors", "neighbors-each")])
    assert lines[::2] == lines[1::2]


def test_real_data():
    x, labels = datasets.load_digits(return_X_y=True)
    x = np.tile(x, (7, 1)) + np.random.default_rng(724).normal(size=(7 * len(x), 64)) * 0.01
    cases = [(x[: 1797 * 2, :], x[1797 * 6 :][:60], 5)]
    iris = datasets.load_iris().data
    cancer = datasets.load_breast_cancer().data
    cases += [(iris[::2], iris[1::2], 7), (cancer[::2], cancer[1::2], 4)]
    for (rows, queries, k), found in zip(cases, search(cases)):
        np.testing.assert_array_equal(found, by_definition(rows, queries, k))
