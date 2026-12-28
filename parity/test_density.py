"""The rows near a point, and DBSCAN, against scikit-learn and against their definitions."""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KDTree, radius_neighbors_graph

from harness import SPECIAL, matrix, plain_distance, run, to_word


def lists(line):
    words = [int(word) for word in line.split()]
    out, at = [], 0
    while at < len(words):
        out.append(words[at + 1 : at + 1 + words[at]])
        at += 1 + words[at]
    return out


def within(rows, points, limit, threads=1):
    return f"within {threads} {to_word(limit)} {matrix(rows)} {matrix(points)}"


def density(rows, reach, least, threads=1):
    return f"density {threads} {to_word(reach)} {least} {matrix(rows)}"


def clusters(line, size):
    words = line.split()
    labels = np.array([-1 if word == "-" else int(word) for word in words[:size]], dtype=int)
    count = int(words[size])
    seeds = [int(word) for word in words[size + 1 : size + 1 + count]]
    cores = np.array([word == "1" for word in words[size + 1 + count :]], dtype=bool)
    assert len(cores) == size
    return labels, seeds, cores


def by_definition(rows, reach, least):
    """The definition, computed in the plainest way."""
    limit = float(reach) * float(reach)
    near = [[j for j in range(len(rows)) if plain_distance(rows[i], rows[j]) <= limit] for i in range(len(rows))]
    cores = [len(some) >= least for some in near]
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


def check(rows, reach, least, line):
    labels, seeds, cores = clusters(line, len(rows))
    theirs = DBSCAN(eps=reach, min_samples=least).fit(rows)
    np.testing.assert_array_equal(labels, theirs.labels_)
    np.testing.assert_array_equal(np.flatnonzero(cores), theirs.core_sample_indices_)
    assert seeds == [int(np.flatnonzero((labels == k) & cores)[0]) for k in range(labels.max(initial=-1) + 1)]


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
