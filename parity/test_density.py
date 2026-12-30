"""The rows near a point, and DBSCAN, against scikit-learn and against their definitions."""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KDTree, radius_neighbors_graph

from harness import SPECIAL, matrix, of_word, plain_distance, run, to_word, vector
from histogram import plain_total


def lists(line):
    words = [int(word) for word in line.split()]
    out, at = [], 0
    while at < len(words):
        out.append(words[at + 1 : at + 1 + words[at]])
        at += 1 + words[at]
    return out


def within(rows, points, limit, threads=1):
    return f"within {threads} {to_word(limit)} {matrix(rows)} {matrix(points)}"


def density(rows, reach, least, threads=1, weights=None):
    name, last = ("density", "") if weights is None else ("density-weighted", vector(weights))
    return f"{name} {threads} {to_word(reach)} {least} {matrix(rows)} {last}"


def clusters(line, size):
    words = line.split()
    labels = np.array([-1 if word == "-" else int(word) for word in words[:size]], dtype=int)
    count = int(words[size])
    seeds = [int(word) for word in words[size + 1 : size + 1 + count]]
    cores = np.array([word == "1" for word in words[size + 1 + count :]], dtype=bool)
    assert len(cores) == size
    return labels, seeds, cores


def by_definition(rows, reach, least, weights=None):
    """The definition, computed in the plainest way."""
    limit = float(reach) * float(reach)
    near = [[j for j in range(len(rows)) if plain_distance(rows[i], rows[j]) <= limit] for i in range(len(rows))]
    if weights is None:
        cores = [len(some) >= least for some in near]
    else:
        listed = list(weights) + [0.0] * len(rows)
        cores = [plain_total(listed[j] for j in some) >= least for some in near]
    labels, seeds = [-1] * len(rows), []
    for i in range(len(rows)):
        if cores[i] and labels[i] < 0:
            reached, new = {i}, [i]
            while new:
                m = new.pop()
                for j in near[m] if cores[m] else []:
                    if j not in reached:
                        reached.add(j)
                        new.append(j)
            for j in reached:
                if labels[j] < 0:
                    labels[j] = len(seeds)
            seeds.append(i)
    return np.array(labels, dtype=int), seeds, np.array(cores, dtype=bool)


def check(rows, reach, least, line, weights=None):
    labels, seeds, cores = clusters(line, len(rows))
    theirs = DBSCAN(eps=reach, min_samples=least).fit(rows, sample_weight=weights)
    np.testing.assert_array_equal(labels, theirs.labels_)
    np.testing.assert_array_equal(np.flatnonzero(cores), theirs.core_sample_indices_)
    assert seeds == [int(np.flatnonzero((labels == k) & cores)[0]) for k in range(labels.max(initial=-1) + 1)]


def planted(rows, threads=0):
    """What the tree of the rows is: (the places of each leaf, the depth of each leaf), once all boxes are checked."""
    line = run([f"planted {threads} {matrix(rows)}"])[0]
    if line == "-":
        return None
    words = iter(line.split())
    leaves, depths = [], []

    def sides():
        return np.array([[of_word(next(words)), of_word(next(words))] for _ in range(int(next(words)))])

    def read(depth):
        if next(words) == "few":
            leaves.append([int(next(words)) for _ in range(int(next(words)))])
            depths.append(depth)
            return leaves[-1]
        found = []
        for _ in range(2):
            box = sides()
            some = read(depth + 1)
            # The least box, not just one that is large enough.
            np.testing.assert_array_equal(box, np.stack([rows[some].min(axis=0), rows[some].max(axis=0)], axis=1))
            found += some
        return found

    assert sorted(read(0)) == list(range(len(rows)))
    assert next(words, None) is None
    return leaves, depths


def test_trees():
    """Each row is in one leaf, each box is the least one, and rows that differ are divided."""
    rng = np.random.default_rng(770)
    for height, width in ((0, 0), (1, 3), (32, 2), (33, 2), (700, 1), (3000, 4), (9000, 3), (20000, 2)):
        for kind in range(5):
            rows = rng.normal(size=(height, width))
            if kind == 1:
                rows = np.round(rows)
            elif kind == 2:
                rows = np.exp(rows * 5)
            elif kind == 3:
                # Nearly all rows are equal, so that a few of them hardly ever tell where to divide.
                rows = np.where(rng.random((height, 1)) < 0.99, 0.1, rows)
            elif kind == 4:
                rows = rng.choice([-1.7e308, 1.7e308, 0.0, -0.0, 5e-324], size=(height, width))
            for threads in (0, 1, 2, 3, 4, 9):
                leaves, depths = planted(rows, threads)
                for some in leaves:
                    assert len(some) <= 32 or len(np.unique(rows[some], axis=0)) == 1
                if kind == 0 and height > 1:
                    # Not much deeper than if each division were in the middle.
                    assert max(depths) <= np.log2(max(height, 32) / 32) + 8 + threads
    for value in (np.nan, np.inf, -np.inf):
        rows = rng.normal(size=(5000, 3))
        rows[4321, 1] = value
        assert planted(rows) is None and planted(rows, 4) is None


def test_threads_plant_trees_for_the_same_answers():
    rng = np.random.default_rng(771)
    rows = np.concatenate([rng.normal(size=(6000, 3)), np.round(rng.normal(size=(6000, 3)) * 4) / 4])
    points = rows[rng.integers(0, len(rows), 300)] + rng.choice([0, 0.25, 0.01], size=(300, 3))
    lines = run([within(rows, points, 0.0625, threads) for threads in (1, 2, 3, 4, 7, 100)])
    assert len(set(lines)) == 1
    theirs = KDTree(rows).query_radius(points, 0.25, sort_results=False)
    # Those exactly at the limit depend on rounding only if they aren't on the grid.
    assert [len(some) for some in lists(lines[0])] == [len(some) for some in theirs]


def test_within_is_a_comparison_with_every_row():
    """Bit for bit, on ordinary numbers, on few different values and on wild ones, which have no tree."""
    rng = np.random.default_rng(700)
    cases = []
    for case in range(240):
        width, height = int(rng.integers(1, 6)), int(rng.choice([0, 1, 7, 32, 33, 64, 65, 200, 400]))
        shape, kind = (height, width), case % 6
        if kind == 0:
            rows, points = rng.normal(size=shape), rng.normal(size=(6, width))
        elif kind == 1:
            rows, points = rng.integers(-3, 4, shape).astype(float), rng.integers(-3, 4, (6, width)).astype(float)
        elif kind == 2:
            rows, points = (rng.normal(size=s) * 10.0 ** rng.integers(-160, 155, size=s) for s in (shape, (6, width)))
        elif kind == 3:
            rows, points = (rng.choice(SPECIAL, size=s) for s in (shape, (6, width)))
        elif kind == 4:
            rows, points = rng.choice([0.0, -0.0, 5e-324, 1e-162, 1e-154, 1e154, 1.7e308, -1.7e308], size=shape), rng.normal(size=(6, width)) * 1e154
        else:
            rows, points = np.zeros(shape) + 0.1, np.zeros((6, width)) + rng.choice([0.1, 0.2, 0.3])
        distances = [[plain_distance(point, row) for row in rows] for point in points]
        # Often a limit that is exactly the distance to a row.
        some = [d for d in np.ravel(distances) if not np.isnan(d)] or [1.0]
        limit = float(rng.choice(some)) if case % 4 else float(rng.choice([0.0, 1.0, np.inf, np.nan, -1.0]))
        cases.append((rows, points, limit, [[i for i, d in enumerate(row) if d <= limit] for row in distances]))
    for (rows, points, limit, expected), line in zip(cases, run([within(*case[:3]) for case in cases])):
        assert lists(line) == expected


def test_within_survives_ragged_tables():
    rng = np.random.default_rng(701)
    cases = []
    for _ in range(80):
        rows = [rng.normal(size=int(rng.integers(0, 4))) for _ in range(int(rng.integers(0, 90)))]
        points = [rng.normal(size=int(rng.integers(0, 4))) for _ in range(5)]
        cases.append((rows, points, 1.0))
    for (rows, points, limit), line in zip(cases, run([within(*case) for case in cases])):
        assert lists(line) == [[i for i, row in enumerate(rows) if plain_distance(point, row) <= limit] for point in points]


@pytest.mark.parametrize("width", [1, 2, 3, 8, 20])
def test_within_against_a_tree(width):
    rng = np.random.default_rng(702 + width)
    rows, points = rng.normal(size=(1500, width)), rng.normal(size=(400, width))
    reach = 0.4 * np.sqrt(width)
    theirs = [sorted(int(i) for i in some) for some in KDTree(rows).query_radius(points, reach)]
    for line in run([within(rows, points, reach * reach, threads) for threads in (1, 3)]):
        assert lists(line) == theirs


@pytest.mark.parametrize("least", [1, 2, 5, 12])
def test_density(least):
    rng = np.random.default_rng(710 + least)
    cases = []
    for case in range(60):
        width, height = int(rng.integers(1, 5)), int(rng.integers(1, 260))
        centers = rng.normal(size=(int(rng.integers(1, 6)), width)) * 4
        rows = centers[rng.integers(0, len(centers), height)] + rng.normal(size=(height, width)) * rng.choice([0.2, 0.6, 1.0])
        cases.append((rows, float(rng.uniform(0.1, 1.5)), least, 1 + case % 3))
    for (rows, reach, least, _), line in zip(cases, run([density(*case) for case in cases])):
        check(rows, reach, least, line)


def test_a_row_between_two_clusters():
    """Rows on a line of whole numbers: many are near cores of two clusters, and distances equal the limit."""
    rng = np.random.default_rng(720)
    cases = []
    for _ in range(300):
        rows = rng.integers(0, 40, (int(rng.integers(1, 60)), 1)).astype(float)
        cases.append((rows, float(rng.integers(1, 4)), int(rng.integers(1, 8))))
    cases.append((np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])[[4, 5, 6, 3, 0, 1, 2]], 1.0, 3))
    for (rows, reach, least), line in zip(cases, run([density(*case) for case in cases])):
        check(rows, reach, least, line)


def test_density_by_definition():
    """Also with infinities, NaNs and ragged rows, which scikit-learn refuses."""
    rng = np.random.default_rng(721)
    cases = []
    for case in range(160):
        width, height = int(rng.integers(1, 4)), int(rng.integers(0, 60))
        rows = [list(row) for row in rng.integers(-3, 4, (height, width)).astype(float)]
        for _ in range(case % 4 if height else 0):
            i = int(rng.integers(height))
            rows[i] = rows[i][:-1] if rng.random() < 0.5 else [float(rng.choice(SPECIAL)) for _ in rows[i]]
        cases.append((rows, float(rng.choice([0.0, 1.0, 1.5, -1.0, np.inf, np.nan])), int(rng.integers(0, 6))))
    for (rows, reach, least), line in zip(cases, run([density(*case) for case in cases])):
        labels, seeds, cores = clusters(line, len(rows))
        expected = by_definition(rows, reach, least)
        np.testing.assert_array_equal(labels, expected[0])
        assert seeds == expected[1]
        np.testing.assert_array_equal(cores, expected[2])


def test_weights_by_definition():
    """Wild weights, and lists of them that are too short or too long."""
    rng = np.random.default_rng(722)
    cases = []
    for case in range(240):
        width, height = int(rng.integers(1, 4)), int(rng.integers(0, 60))
        rows = [list(row) for row in rng.integers(-3, 4, (height, width)).astype(float)]
        size = height if case % 4 else int(rng.integers(0, 2 * height + 1))
        weights = [rng.random(size) * 3, rng.normal(size=size) * 4, np.full(size, 0.1), rng.choice(SPECIAL + [1.0, 2.0, 3.0], size=size)][case % 3 + (case % 7 == 0)]
        cases.append((rows, float(rng.choice([0.0, 1.0, 1.5])), int(rng.integers(0, 6)), 1 + case % 3, weights))
    cores_seen = 0
    for (rows, reach, least, _, weights), line in zip(cases, run([density(*case) for case in cases])):
        labels, seeds, cores = clusters(line, len(rows))
        expected = by_definition(rows, reach, least, weights)
        np.testing.assert_array_equal(labels, expected[0])
        assert seeds == expected[1]
        np.testing.assert_array_equal(cores, expected[2])
        cores_seen += 0 < cores.sum() < len(rows)
    assert cores_seen > 60


@pytest.mark.parametrize("kind", ["real", "eighths", "below zero", "mostly zero"])
def test_weights_against_scikit_learn(kind):
    """Sums of eighths are exact, so they often equal the limit."""
    rng = np.random.default_rng(723)
    cases = []
    for case in range(80):
        width, height = int(rng.integers(1, 5)), int(rng.integers(1, 260))
        centers = rng.normal(size=(int(rng.integers(1, 6)), width)) * 4
        rows = centers[rng.integers(0, len(centers), height)] + rng.normal(size=(height, width)) * rng.choice([0.2, 0.6, 1.0])
        if case % 2:
            rows = np.round(rows * 2) / 2
        weights = {
            "real": rng.random(height) * 3,
            "eighths": rng.integers(0, 17, size=height) / 8,
            "below zero": rng.integers(-8, 17, size=height) / 8,
            "mostly zero": np.where(rng.random(height) < 0.8, 0.0, 4.0),
        }[kind]
        weights[0] = 1.0  # scikit-learn wants one that isn't 0.
        cases.append((rows, float(rng.choice([0.5, 1.0, 1.5])), int(rng.integers(1, 9)), 1 + case % 3, weights))
    for (rows, reach, least, _, weights), line in zip(cases, run([density(*case) for case in cases])):
        check(rows, reach, least, line, weights)


def test_a_whole_weight_is_that_many_rows():
    rng = np.random.default_rng(724)
    requests, sizes = [], []
    for case in range(60):
        rows = np.round(rng.normal(size=(120, 2)) * 4) / 4
        weights = rng.integers(1, 5, size=120)
        again = np.repeat(np.arange(120), weights)
        requests += [density(rows, 0.5, 12, 1, weights.astype(float)), density(rows[again], 0.5, 12), density(rows, 0.5, 12, 1, np.ones(120)), density(rows, 0.5, 12)]
        sizes.append(again)
    lines = run(requests)
    for i, again in enumerate(sizes):
        few, many, ones, none = lines[4 * i : 4 * i + 4]
        few, many = clusters(few, 120), clusters(many, len(again))
        np.testing.assert_array_equal(few[0][again], many[0])
        np.testing.assert_array_equal(few[2][again], many[2])
        assert ones == none


def test_real_data_and_shapes():
    """The tables that scikit-learn's guide shows, with several threads."""
    cases = []
    for table, reach, least in [
        (datasets.make_moons(1500, noise=0.05, random_state=1)[0], 0.12, 5),
        (datasets.make_circles(1500, factor=0.5, noise=0.05, random_state=1)[0], 0.1, 6),
        (datasets.make_blobs(1500, random_state=8)[0], 0.8, 10),
        (datasets.load_iris().data, 0.5, 5),
        (datasets.load_wine().data / datasets.load_wine().data.std(axis=0), 2.2, 6),
        (datasets.load_digits().data, 22.0, 5),
    ]:
        cases += [(table, reach, least, threads) for threads in (1, 4)]
    lines = run([density(*case) for case in cases])
    for (rows, reach, least, _), line in zip(cases, lines):
        check(rows, reach, least, line)
    assert lines[::2] == lines[1::2]
    moons = clusters(lines[0], 1500)[0]
    assert moons.max() == 1


def test_a_long_chain():
    """One cluster that is as deep as it is long."""
    rows = np.arange(6000.0)[:, None]
    labels, seeds, cores = clusters(run([density(rows, 1.0, 2, 2)])[0], len(rows))
    assert (labels == 0).all() and seeds == [0] and cores.all()
    assert radius_neighbors_graph(rows, 1.0, include_self=True).nnz == 3 * 6000 - 2
