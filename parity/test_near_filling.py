"""Holes filled by the nearest rows, against scikit-learn's `KNNImputer` and against plain Python where rows are equally near."""

import math

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.impute import KNNImputer

from harness import SPECIAL, close, floats, matrix, run

DATA = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "diabetes": load_diabetes, "digits": load_digits}


def request(rows, points, k=5, by_distance=False, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return f"near-fill {k} {int(by_distance)} {threads} {width} {matrix(rows)} {matrix(points)}"


def filled(rows, point, k, by_distance):
    """The definition, row by row. Of equally near rows it takes the first."""
    out = []
    for j, x in enumerate(point):
        if not math.isnan(x):
            out.append(x)
            continue
        there = [i for i in range(len(rows)) if not math.isnan(rows[i][j])]
        reaches = []
        for i in there:
            both = [(p - q) ** 2 for p, q in zip(point, rows[i]) if not math.isnan(p) and not math.isnan(q)]
            if both:
                reaches.append((sum(both) * len(point) / len(both), i))
        best = sorted(reaches)[:k]
        if not best:
            out.append(float(np.mean([rows[i][j] for i in there])) if there else 0.0)
        elif by_distance and best[0][0] == 0:
            out.append(float(np.mean([rows[i][j] for reach, i in best if reach == 0])))
        else:
            weights = [1 / math.sqrt(reach) if by_distance else 1.0 for reach, _ in best]
            out.append(sum(w * rows[i][j] for w, (_, i) in zip(weights, best)) / sum(weights))
    return out


@pytest.mark.parametrize("by_distance", [False, True])
def test_random_tables_against_scikit_learn(by_distance):
    requests, expected = [], []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        rows = rng.normal(size=(int(rng.integers(2, 80)), int(rng.integers(1, 9)))) * 10.0 ** rng.integers(-3, 4)
        rows[rng.random(rows.shape) < rng.choice([0.05, 0.3, 0.7])] = np.nan
        points = np.vstack([rows, np.where(rng.random((20, rows.shape[1])) < 0.3, np.nan, rng.normal(size=(20, rows.shape[1])))])
        k = int(rng.integers(1, 9))
        way = KNNImputer(n_neighbors=k, weights="distance" if by_distance else "uniform", keep_empty_features=True).fit(rows)
        requests.append(request(rows, points, k, by_distance, 1 + seed % 3))
        there = way.transform(points)
        # In a column that no learned row has, scikit-learn puts 0 even over the numbers that are there. Ours keeps those.
        empty = np.isnan(rows).all(axis=0)
        assert (there[:, empty] == 0).all()
        expected.append(np.where(empty & ~np.isnan(points), points, there))
    for line, there in zip(run(requests), expected):
        close(floats(line), there.ravel(), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("by_distance", [False, True])
def test_ties_by_the_definition(by_distance):
    requests, expected = [], []
    for seed in range(80):
        rng = np.random.default_rng(seed)
        rows = rng.integers(0, 4, size=(int(rng.integers(1, 30)), int(rng.integers(1, 5)))).astype(float)
        rows[rng.random(rows.shape) < 0.3] = np.nan
        points = np.vstack([rows, np.full((1, rows.shape[1]), np.nan)])
        k = int(rng.integers(1, 6))
        requests.append(request(rows, points, k, by_distance))
        expected.append([filled(rows.tolist(), point, k, by_distance) for point in points.tolist()])
    for line, there in zip(run(requests), expected):
        close(floats(line), np.ravel(there), rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("name", DATA)
def test_real_data(name):
    rows = DATA[name](return_X_y=True)[0][:900]
    rng = np.random.default_rng(1)
    holes = np.where(rng.random(rows.shape) < 0.1, np.nan, rows)
    # In small whole numbers many rows are equally near, and scikit-learn takes any of them. A little noise parts them.
    holes = holes + rng.normal(size=rows.shape) * 1e-3 * rows.std()
    way = KNNImputer(n_neighbors=5).fit(holes[:600])
    one, more = run([request(holes[:600], holes, threads=1), request(holes[:600], holes, threads=4)])
    assert one == more
    close(floats(one), way.transform(holes).ravel(), rtol=1e-9, atol=1e-12)


def test_edges():
    hole = math.nan
    rows = [[1.0, hole], [2.0, hole], [4.0, hole]]
    # Nobody has the second column, and nobody shares a column with the last point.
    close(floats(run([request(rows, [[1.0, hole], [hole, hole], [hole, 3.0]], 1)])[0]), [1, 0, 7 / 3, 0, 7 / 3, 3], rtol=1e-15)
    # With no neighbors at all it is the mean, and with too few of them they do.
    close(floats(run([request([[1.0, 5.0], [2.0, 7.0]], [[1.0, hole]], 0)])[0]), [1, 6], rtol=1e-15)
    close(floats(run([request([[1.0, 5.0], [2.0, 7.0]], [[1.0, hole]], 9)])[0]), [1, 6], rtol=1e-15)
    # Short rows have zeros at the end, and long ones are cut.
    close(floats(run([request([[0.0, 5.0], [2.0, 7.0]], [[], [hole], [1.9, hole, 8.0]], 1)])[0]), [0, 0, 0, 0, 1.9, 7], rtol=1e-15)
    assert floats(run([request([], [[hole, 2.0]], width=2)])[0]).tolist() == [0, 2]


def test_wild_numbers():
    rng, requests = np.random.default_rng(2), []
    for seed in range(60):
        rows = rng.choice(SPECIAL, size=(int(rng.integers(0, 9)), 3))
        requests.append(request(rows, rng.choice(SPECIAL, size=(5, 3)), 1 + seed % 4, seed % 2, width=3))
    assert all(len(line.split()) == 15 for line in run(requests))
