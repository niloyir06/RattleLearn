"""Hierarchical clustering against scipy, scikit-learn and the definition."""

import math

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster
from scipy.cluster.hierarchy import linkage as joined_by_scipy
from sklearn import datasets
from sklearn.cluster import AgglomerativeClustering

from harness import SPECIAL, close, fma, matrix, of_word, plain_distance, run, same_bits, to_word

LINKAGES = ["ward", "average", "complete", "single"]


def hierarchy(rows, name, count=1, limit=math.inf, threads=1):
    return f"hierarchy {LINKAGES.index(name)} {threads} {count} {to_word(limit)} {matrix(rows)}"


def answer(line):
    words = line.split()
    size, at = int(words[0]), 1 + 3 * int(words[0])
    joins = [(int(words[i]), int(words[i + 1]), of_word(words[i + 2])) for i in range(1, at, 3)]
    assert len(joins) == size
    height = int(words[at])
    labels = [int(word) for word in words[at + 1 : at + 1 + height]]
    within = [int(word) for word in words[at + 2 + height :]]
    assert len(within) == height == int(words[at + 1 + height])
    return joins, labels, within


def in_order(labels):
    """The same clusters, numbered in the order of their first rows."""
    names = {}
    return [names.setdefault(label, len(names)) for label in labels]


def by_definition(rows, name):
    """The joins, always looking at all gaps, one operation after the other."""
    f, n = np.float64, len(rows)
    root = np.sqrt if name == "average" else lambda x: x
    gaps = [[f(math.inf) if i == j else root(f(plain_distance(rows[i], rows[j]))) for j in range(n)] for i in range(n)]
    sizes, joins = [f(1.0)] * n, []

    def first_least(xs):
        at = 0
        for i, x in enumerate(xs):
            at = i if x < xs[at] else at
        return at

    def fused(x, y, z):
        return f(fma(float(x), float(y), float(z)))
    for _ in range(n - 1):
        nearest = [first_least(row) for row in gaps]
        p = first_least([row[at] for row, at in zip(gaps, nearest)])
        q, gap = nearest[p], gaps[p][nearest[p]]
        a, b = min(p, q), max(p, q)
        if not (a < b and gap < math.inf):
            break
        joins.append((a, b, gap if name == "average" else np.sqrt(gap)))
        new = []
        for k in range(n):
            x, y, s, t, u = gaps[a][k], gaps[b][k], sizes[a], sizes[b], sizes[k]
            if k in (a, b):
                new.append(f(math.inf))
            elif name == "ward":
                new.append((fused(s + u, x, (t + u) * y) - u * gaps[a][b]) / (s + t + u))
            elif name == "average":
                new.append(fused(s, x, t * y) / (s + t))
            elif name == "complete":
                new.append(y if x < y else x)
            else:
                new.append(y if y < x else x)
        for k in range(n):
            gaps[k][a], gaps[k][b] = new[k], f(math.inf)
        gaps[a], gaps[b] = list(new), [f(math.inf)] * n
        sizes[a] = sizes[a] + sizes[b]
    return joins


def labels_after(size, joins):
    owners = list(range(size))
    for into, from_, _ in joins:
        owners = [into if owner == from_ else owner for owner in owners]
    return in_order(owners)


@pytest.mark.parametrize("name", LINKAGES)
def test_the_definition(name):
    """Bit for bit, also with ties, wild sizes, infinities, NaNs and ragged rows."""
    rng = np.random.default_rng(800 + LINKAGES.index(name))
    cases = []
    for case in range(150):
        width, height, kind = int(rng.integers(1, 4)), int(rng.integers(0, 22)), case % 5
        shape = (height, width)
        if kind == 0:
            rows = rng.normal(size=shape)
        elif kind == 1:
            rows = rng.integers(-2, 3, shape).astype(float)
        elif kind == 2:
            rows = rng.normal(size=shape) * 10.0 ** rng.integers(-170, 155, size=shape)
        elif kind == 3:
            rows = np.where(rng.random(shape) < 0.1, rng.choice(SPECIAL, size=shape), rng.normal(size=shape))
        else:
            rows = [rng.normal(size=int(rng.integers(0, 4))) for _ in range(height)]
        with np.errstate(all="ignore"):
            expected = by_definition(rows, name)
        gaps = [gap for _, _, gap in expected]
        limit = float(rng.choice(gaps)) if gaps and case % 3 else float(rng.choice([0.0, 1.0, math.inf, math.nan]))
        cases.append((rows, name, int(rng.integers(0, 25)), limit, expected))
    for (rows, _, count, limit, expected), line in zip(cases, run([hierarchy(*case[:4]) for case in cases])):
        joins, labels, within = answer(line)
        assert [join[:2] for join in joins] == [join[:2] for join in expected]
        same_bits([join[2] for join in joins], [join[2] for join in expected])
        assert labels == labels_after(len(rows), expected[: max(len(rows) - count, 0)])
        under = next((i for i, join in enumerate(expected) if not join[2] < limit), len(expected))
        assert within == labels_after(len(rows), expected[:under])


@pytest.mark.parametrize("name", LINKAGES)
def test_scipy_and_scikit_learn(name):
    rng = np.random.default_rng(810 + LINKAGES.index(name))
    cases = []
    for case in range(60):
        height, width = int(rng.integers(2, 150)), int(rng.integers(1, 6))
        centers = rng.normal(size=(int(rng.integers(1, 6)), width)) * 5
        rows = centers[rng.integers(0, len(centers), height)] + rng.normal(size=(height, width))
        steps = joined_by_scipy(rows, name)
        cut = int(rng.integers(0, height - 1))
        limit = float(steps[cut, 2] * 1.0000001)
        cases.append((rows, name, int(rng.integers(1, height + 1)), limit, steps))
    for (rows, _, count, limit, steps), line in zip(cases, run([hierarchy(*case[:4]) for case in cases])):
        joins, labels, within = answer(line)
        assert len(joins) == len(rows) - 1
        close([join[2] for join in joins], steps[:, 2], rtol=1e-9)
        theirs = AgglomerativeClustering(count, linkage=name).fit(rows)
        assert labels == in_order(theirs.labels_)
        assert within == in_order(fcluster(steps, limit, "distance"))
        assert within == in_order(AgglomerativeClustering(None, distance_threshold=limit, linkage=name).fit(rows).labels_)


@pytest.mark.parametrize("name", LINKAGES)
def test_real_data_and_shapes(name):
    cases = [
        (datasets.load_iris().data + np.random.default_rng(820).normal(size=(150, 4)) * 1e-6, 3),
        (datasets.load_wine().data, 3),
        (datasets.load_breast_cancer().data, 2),
        (datasets.make_moons(700, noise=0.05, random_state=1)[0], 2),
        (datasets.make_circles(700, factor=0.5, noise=0.05, random_state=1)[0], 2),
        (datasets.make_blobs(900, centers=5, random_state=8)[0], 5),
    ]
    lines = run([hierarchy(rows, name, count, threads=threads) for threads in (4, 1, 3) for rows, count in cases])
    assert lines[:6] == lines[6:12] == lines[12:]
    for (rows, count), line in zip(cases, lines):
        joins, labels, _ = answer(line)
        close([join[2] for join in joins], joined_by_scipy(rows, name)[:, 2], rtol=1e-9)
        assert labels == in_order(AgglomerativeClustering(count, linkage=name).fit(rows).labels_)


@pytest.mark.parametrize("name", LINKAGES)
def test_a_larger_table_by_definition(name):
    """More than a few groups of 8, on several threads, with a last group that isn't full."""
    rng = np.random.default_rng(830)
    tables = [rng.normal(size=(67, 5)), rng.integers(0, 6, (90, 2)).astype(float)]
    for rows, line in zip(tables, run([hierarchy(rows, name, 7, 1.0, 3) for rows in tables])):
        expected = by_definition(rows, name)
        joins, labels, _ = answer(line)
        assert [join[:2] for join in joins] == [join[:2] for join in expected]
        same_bits([join[2] for join in joins], [join[2] for join in expected])
        assert labels == labels_after(len(rows), expected[: len(rows) - 7])


def joined(line):
    """The joins from a walk, or None if there was none."""
    if line == "-":
        return None
    words = line.split()
    assert len(words) == 1 + 3 * int(words[0])
    return [(int(words[i]), int(words[i + 1]), of_word(words[i + 2])) for i in range(1, len(words), 3)]


def single_by_table(rows):
    """The definition with whole tables. It is exact if the items are small whole numbers."""
    rows = np.asarray(rows, dtype=float)
    gaps = ((rows[:, None, :] - rows[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(gaps, math.inf)
    joins = []
    for _ in range(len(rows) - 1):
        p, q = divmod(int(np.argmin(gaps)), len(rows))
        a, b = min(p, q), max(p, q)
        joins.append((a, b, math.sqrt(gaps[p, q])))
        new = np.minimum(gaps[a], gaps[b])
        new[[a, b]] = math.inf
        gaps[a], gaps[:, a], gaps[b], gaps[:, b] = new, new, math.inf, math.inf
    return joins


def test_single_linkage_by_a_walk():
    """Whenever all distances are finite, the joins come from a walk, and they are those of the definition."""
    rng = np.random.default_rng(840)
    cases = []
    for case in range(200):
        width, height, kind = int(rng.integers(1, 6)), int(rng.integers(1, 30)), case % 5
        shape = (height, width)
        if kind == 0:
            rows = rng.normal(size=shape)
        elif kind == 1:
            rows = rng.integers(0, 3, shape).astype(float)
        elif kind == 2:
            rows = rng.normal(size=shape) * 10.0 ** rng.integers(-170, 150, size=shape)
        elif kind == 3:
            rows = np.repeat(rng.normal(size=(1 + height // 3, width)), 3, axis=0)
        else:
            rows = rng.choice([0.0, -0.0, 5e-324, 1e-200, 1.0], size=shape)
        cases.append(rows)
    lines = run([f"joined {matrix(rows)}" for rows in cases] + [hierarchy(rows, "single") for rows in cases])
    for rows, line, whole in zip(cases, lines, lines[len(cases) :]):
        expected, joins = by_definition(rows, "single"), joined(line)
        assert len(expected) == len(rows) - 1
        assert [join[:2] for join in joins] == [join[:2] for join in expected]
        same_bits([join[2] for join in joins], [join[2] for join in expected])
        assert answer(whole)[0] == joins


def test_single_linkage_with_many_ties():
    """Grids, equal rows and few values, where the order of the rows decides which clusters are joined."""
    rng = np.random.default_rng(841)
    grid = np.array([(x, y) for x in range(17) for y in range(16)], dtype=float)
    tables = [
        grid,
        grid[rng.permutation(len(grid))],
        np.array([(x, y, z) for x in range(6) for y in range(7) for z in range(6)], dtype=float)[rng.permutation(252)],
        np.zeros((250, 3)),
        np.arange(260.0)[rng.permutation(260)][:, None],
        rng.integers(0, 2, (240, 12)).astype(float),
        rng.integers(0, 4, (240, 4)).astype(float),
        rng.integers(0, 40, (250, 2)).astype(float),
        np.repeat(rng.integers(0, 9, (60, 2)), 4, axis=0).astype(float),
        np.concatenate([grid[:100], grid[:100] + 100, grid[:60] * 3 + 500]),
    ]
    for height in (7, 8, 9, 15, 16, 17, 64, 65):
        tables.append(rng.integers(0, 6, (height, 2)).astype(float))
    for rows, line in zip(tables, run([f"joined {matrix(rows)}" for rows in tables])):
        assert joined(line) == single_by_table(rows)


def test_single_linkage_without_a_walk():
    """What the walk leaves to the comparison of all pairs."""
    near = [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
    none = [
        [],
        [[0.0, math.inf], *near],
        [*near, [math.nan, 0.0]],
        [*near, [1.0]],
        [*near, [1.0, 2.0, 3.0]],
        [*near, [1e200, 0.0]],
    ]
    some = [[[]], [[], [], []], [[1.0]], [[1e200, 0.0]], [[1e153], [-1e153], [0.0]]]
    lines = run([f"joined {matrix(rows)}" for rows in none + some])
    assert [joined(line) for line in lines[: len(none)]] == [None] * len(none)
    for rows, line in zip(some, lines[len(none) :]):
        assert joined(line) == by_definition(rows, "single")
    for rows, line in zip(none, run([hierarchy(rows, "single") for rows in none])):
        with np.errstate(all="ignore"):
            assert answer(line)[0] == by_definition(rows, "single")


def test_single_linkage_of_many_rows():
    rng = np.random.default_rng(842)
    tables = [rng.normal(size=(3000, 3)), datasets.make_moons(4000, noise=0.03, random_state=5)[0], rng.normal(size=(1500, 30))]
    for rows, line in zip(tables, run([f"joined {matrix(rows)}" for rows in tables])):
        joins = joined(line)
        close([join[2] for join in joins], joined_by_scipy(rows, "single")[:, 2], rtol=1e-9)
        for count in (2, 7, 100):
            theirs = AgglomerativeClustering(count, linkage="single").fit(rows).labels_
            assert labels_after(len(rows), joins[: len(rows) - count]) == in_order(theirs)


def test_the_ends():
    rows = np.array([[0.0], [1.0], [5.0], [5.5]])
    lines = run([hierarchy(rows, "single", count, limit) for count, limit in [(0, 0.0), (1, 0.5), (2, 0.6), (3, 1.5), (4, 9.0), (9, math.nan)]])
    found = [answer(line) for line in lines]
    assert found[0][0] == [(2, 3, 0.5), (0, 1, 1.0), (0, 2, 4.0)]
    assert [labels for _, labels, _ in found] == [[0] * 4, [0] * 4, [0, 0, 1, 1], [0, 1, 2, 2], [0, 1, 2, 3], [0, 1, 2, 3]]
    assert [within for _, _, within in found] == [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 2], [0, 0, 1, 1], [0] * 4, [0, 1, 2, 3]]
