"""Principal components against scikit-learn's, and the starts of k-means. Both also against their definitions, to the bit."""

import math

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine, make_blobs
from sklearn.decomposition import PCA

from harness import (
    close, floats, fma, matrix, of_word, plain_chain, plain_distance, plain_dot, plain_sum, ragged, run, same_bits, wild)


def principal(x, points, count, threads=1, exact=False):
    return f"principal {int(exact)} {threads} {count} {x.shape[1]} {matrix(x)} {matrix(points)}"


def read(line, x, points):
    words = line.split()
    count, width = int(words[0]), x.shape[1]
    values = np.array([of_word(word) for word in words[1:]])
    parts = np.split(values, np.cumsum([count, 1, count * width, count * len(points)]))
    return parts[0], parts[1][0], parts[2].reshape(count, width), parts[3].reshape(len(points), count), parts[4].reshape(len(points), width)


def check(x, points, count, line):
    variances, total, directions, there, back = read(line, x, points)
    size = np.sqrt(total)
    theirs = PCA(n_components=count, svd_solver="full").fit(x)
    close(variances, theirs.explained_variance_, rtol=1e-9, atol=1e-12 * total)
    close(total, x.var(axis=0, ddof=1).sum(), rtol=1e-10)
    # The directions stand at right angles, and each is one along which the columns' products only stretch it.
    close(directions @ directions.T, np.eye(count), atol=1e-12)
    spread = np.atleast_2d(np.cov(x.T))
    close(directions @ spread, variances[:, None] * directions, rtol=0, atol=1e-11 * total)
    # Where no two variances are close, there is just one direction, and both choose the same sign.
    gaps = np.abs(np.subtract.outer(theirs.explained_variance_, np.linalg.eigvalsh(spread)))
    for k in range(count):
        if (gaps[k] > 1e-3 * total).sum() == x.shape[1] - 1:
            close(directions[k], theirs.components_[k], atol=1e-9)
            close(there[:, k], theirs.transform(points)[:, k], atol=1e-8 * (size + np.abs(points).max()))
    if count == x.shape[1]:
        close(back, points, rtol=0, atol=1e-10 * (size + np.abs(points).max()))


@pytest.mark.parametrize("exact", [False, True])
def test_principal_components(exact):
    rng = np.random.default_rng(1)
    cases = []
    for _ in range(80):
        width = int(rng.integers(1, 12))
        height = int(rng.integers(width + 2, 80))
        x = rng.normal(size=(height, width)) @ rng.normal(size=(width, width)) + rng.normal(size=width) * 5
        cases.append((x, x[:5] + 0.5, int(rng.integers(1, width + 1))))
    for (x, points, count), line in zip(cases, run([principal(*case, exact=exact) for case in cases])):
        check(x, points, count, line)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("load", [load_iris, load_wine, load_breast_cancer, load_digits])
def test_real_data(load, exact):
    x = load().data
    x = (x - x.mean(0)) / np.where(x.std(0) == 0, 1, x.std(0))
    for count in [2, x.shape[1]]:
        one, four = run([principal(x, x[:40], count, exact=exact), principal(x, x[:40], count, threads=4, exact=exact)])
        assert one == four
        check(x, x[:40], count, one)


@pytest.mark.parametrize("exact", [False, True])
def test_columns_that_depend_on_others(exact):
    """Then some variances are 0, but the directions still stand at right angles."""
    rng = np.random.default_rng(2)
    base = rng.normal(size=(50, 3))
    x = np.column_stack([base, base @ rng.normal(size=(3, 4)), np.full(50, 2.0)])
    check(x, x[:5], 8, run([principal(x, x[:5], 8, exact=exact)])[0])


def awkward(rng):
    """Tables whose columns depend on others, are equal, constant or of very different sizes."""
    for width, rank in [(1, 1), (2, 1), (9, 2), (30, 3), (64, 1), (120, 3), (120, 60)]:
        yield f"{width} columns of rank {rank}", rng.normal(size=(200, rank)) @ rng.normal(size=(rank, width))
        yield f"{width} columns of rank {rank}, whole", (rng.integers(-3, 4, size=(200, rank)) @ rng.integers(-2, 3, size=(rank, width))) * 1.0
    yield "all equal", np.full((20, 6), 3.5)
    yield "one column twice", np.repeat(rng.normal(size=(40, 1)), 2, axis=1)
    yield "as many rows as columns", rng.normal(size=(25, 25))
    yield "two rows", rng.normal(size=(2, 8))
    yield "at right angles", np.kron(np.eye(8), [[1.0], [-1.0]])
    yield "whole numbers", rng.integers(0, 3, size=(50, 12)) * 1.0
    yield "sizes", rng.normal(size=(80, 10)) * 10.0 ** rng.integers(-6, 7, size=10)
    for size in [1e-140, 1e-100, 1e100, 1e140]:
        yield f"all near {size}", rng.normal(size=(40, 7)) * size


@pytest.mark.parametrize("exact", [False, True])
def test_awkward_tables(exact):
    names, cases = zip(*awkward(np.random.default_rng(5)))
    lines = run([principal(x, x[:3], x.shape[1], exact=exact) for x in cases])
    for name, x, line in zip(names, cases, lines):
        variances, total, directions, there, back = read(line, x, x[:3])
        theirs = PCA(svd_solver="covariance_eigh").fit(x) if len(x) >= x.shape[1] else None
        width, size = x.shape[1], np.abs(x).max()
        exact = np.linalg.eigvalsh(np.atleast_2d(np.cov((x / size).T)))[::-1]
        ours = variances / size / size
        assert (variances >= 0).all() and (np.diff(variances) <= 0).all(), name
        close(ours, np.maximum(exact, 0), rtol=0, atol=1e-13 * width * max(exact.max(), 1e-3))
        close(total / size / size, exact.sum(), rtol=1e-11, atol=1e-13)
        close(directions @ directions.T, np.eye(width), rtol=0, atol=1e-13 * width)
        close(back / size, x[:3] / size, rtol=0, atol=1e-13 * width)
        if theirs is not None and 1e-100 <= size <= 1e100:
            close(ours, theirs.explained_variance_ / size / size, rtol=0, atol=1e-13 * width * max(exact.max(), 1e-3))


def precise_variances(x):
    """From one-sided turns in extended precision, which has 11 more binary digits."""
    columns = x.astype(np.longdouble)
    columns = list((columns - columns.mean(0)).T)
    for _ in range(40):
        moved = False
        for p in range(len(columns)):
            for q in range(p + 1, len(columns)):
                a, b, both = columns[p] @ columns[p], columns[q] @ columns[q], columns[p] @ columns[q]
                if abs(both) <= 1e-18 * np.sqrt(a * b):
                    continue
                moved, half = True, (b - a) / (2 * both)
                slope = (1 if half >= 0 else -1) / (abs(half) + np.sqrt(half * half + 1))
                cosine = 1 / np.sqrt(slope * slope + 1)
                columns[p], columns[q] = cosine * columns[p] - cosine * slope * columns[q], cosine * slope * columns[p] + cosine * columns[q]
        if not moved:
            break
    return np.sort(np.array([column @ column for column in columns]))[::-1] / (len(x) - 1)


def test_columns_of_very_different_sizes():
    """The exact way gets all digits even of variances 10^-24 times the greatest. The columns' products have lost them."""
    rng = np.random.default_rng(8)
    cases = [rng.normal(size=(60, width)) * 10.0 ** -rng.permutation(width) for width in range(2, 13)]
    cases = [x - x.mean(0) for x in cases]
    for x, line in zip(cases, run([principal(x, x[:2], x.shape[1], exact=True) for x in cases])):
        close(read(line, x, x[:2])[0], precise_variances(x).astype(float), rtol=1e-12, atol=0)


def test_directions_with_hardly_any_variance():
    """Here each column has a part of the large directions, so 10^-15 of the greatest deviation is the limit of any way."""
    rng = np.random.default_rng(9)
    cases = []
    for width in range(2, 13):
        turn = np.linalg.qr(rng.normal(size=(width, width)))[0]
        cases.append(rng.normal(size=(60, width)) * 10.0 ** -np.arange(width) @ turn)
    for x, line in zip(cases, run([principal(x, x[:2], x.shape[1], exact=True) for x in cases])):
        exact = np.sqrt(precise_variances(x).astype(float))
        ours, theirs = np.sqrt(read(line, x, x[:2])[0]), np.sqrt(PCA(svd_solver="full").fit(x).explained_variance_)
        close(ours, exact, rtol=0, atol=2e-15 * exact[0])
        close(ours, theirs, rtol=0, atol=4e-15 * exact[0])


def test_wide_tables():
    """More columns than rows: the directions past the rank still stand at right angles, and have no variance."""
    rng = np.random.default_rng(10)
    cases = [rng.normal(size=(height, width)) for height, width in [(1, 4), (2, 9), (5, 40), (30, 90), (3, 150)]]
    for x, line in zip(cases, run([principal(x, x, x.shape[1], exact=True) for x in cases])):
        with np.errstate(all="ignore"):
            variances, total, directions, _, back = read(line, x, x)
        close(directions @ directions.T, np.eye(x.shape[1]), rtol=0, atol=1e-12)
        if len(x) > 1:
            theirs = PCA(svd_solver="full").fit(x).explained_variance_
            close(variances[: len(x)], theirs, rtol=0, atol=1e-13 * total)
            assert (variances[len(x) :] <= 1e-28 * total).all()
            close(back, x, rtol=0, atol=1e-12 * np.abs(x).max())


def test_many_rows_and_columns():
    """From 256 columns on, the blocks are larger."""
    x = np.random.default_rng(11).normal(size=(8400, 256)) * np.linspace(1, 3, 256)
    one, four = run([principal(x, x[:3], 5, exact=True), principal(x, x[:3], 5, threads=4, exact=True)])
    assert one == four
    close(read(one, x, x[:3])[0], PCA(5, svd_solver="full").fit(x).explained_variance_, rtol=1e-12)


def mixed(a, xs, b, ys):
    return [fma(b, y, a * x) for x, y in zip(xs, ys)]


def scaled_onto(row, factor, xs):
    return [fma(factor, x, r) for r, x in zip(row, xs)]


def principal_by_definition(x, count):
    """What `principal` in `reduction/specs/Lib.antt` says, step by step."""
    count_of_rows, width = len(x), len(x[0])
    means = [plain_sum(column) / count_of_rows for column in zip(*x)]
    shifted = [[value - mean for value, mean in zip(row, means)] for row in x]
    columns = list(zip(*shifted))
    square = [[plain_chain(a, b) + (0.0 if i == j else 0.0) for j, b in enumerate(columns)] for i, a in enumerate(columns)]
    top = max(abs(value) for row in square for value in row)
    top = top if top > 0 else 1.0
    square = [[value / top for value in row] for row in square]
    turns = [[float(i == j) for j in range(width)] for i in range(width)]
    sides = [0.0] * width
    for k in range(width - 1, 0, -1):
        across = square[k][:k]
        long = math.sqrt(plain_dot(across, across))
        side = long if across[-1] < 0 else 0.0 - long
        across[-1] -= side
        sides[k - 1] = side
        size = plain_dot(across, across)
        if 0 < size:
            by = 2.0 / size
            there = [plain_dot(square[i], across) for i in range(k)]
            other = mixed(by, there, 0.0 - by * by * plain_dot(across, there) / 2.0, across)
            for i in range(k):
                front = scaled_onto(scaled_onto(square[i][:k], 0.0 - across[i], other), 0.0 - other[i], across)
                square[i] = front + square[i][k:]
            there = [plain_chain(across, column) for column in zip(*turns[:k])]
            for i in range(k):
                turns[i] = scaled_onto(turns[i], 0.0 - by * across[i], there)
    heights = [square[i][i] for i in range(width)]
    for first in range(width):
        while True:
            end = first
            while end < width - 1 and 2.0**-52 * (abs(heights[end]) + abs(heights[end + 1])) < abs(sides[end]):
                end += 1
            if end == first:
                break
            half = (heights[first + 1] - heights[first]) / (2.0 * sides[first])
            root = math.sqrt(half * half + 1.0)
            height = heights[end] - heights[first] + sides[first] / (half - root if half < 0 else half + root)
            sine, cosine, shift = 1.0, 1.0, 0.0
            for i in range(end - 1, first - 1, -1):
                f, b = sine * sides[i], cosine * sides[i]
                long = math.sqrt(f * f + height * height)
                sine, cosine = (0.0, 1.0) if long == 0 else (f / long, height / long)
                near = heights[i + 1] - shift
                far = (heights[i] - near) * sine + 2.0 * cosine * b
                shift = sine * far
                sides[i + 1], heights[i + 1], height = long, near + shift, cosine * far - b
                turns[i], turns[i + 1] = mixed(cosine, turns[i], 0.0 - sine, turns[i + 1]), mixed(sine, turns[i], cosine, turns[i + 1])
            heights[first], sides[first], sides[end] = heights[first] - shift, height, 0.0
    return chosen_directions([0.0 if value < 0 else value * top for value in heights], turns, count, count_of_rows), means


def chosen_directions(lengths, turns, count, count_of_rows):
    left, places = list(lengths), []
    for _ in range(count):
        places.append(int(np.argmax(left)))
        left[places[-1]] = -math.inf
    signs = [-1.0 if row[int(np.argmax(np.abs(row)))] < 0 else 1.0 for row in turns]
    directions = [[signs[place] * value for value in turns[place]] for place in places]
    return [lengths[place] / (count_of_rows - 1) for place in places], plain_sum(lengths) / (count_of_rows - 1), directions


def triangle_by_definition(cols):
    height = len(cols[0])
    for k, left in zip(range(len(cols) - 1, -1, -1), range(height, 0, -1)):
        across = cols[k][:left]
        long = math.sqrt(plain_dot(across, across))
        across[-1] -= long if across[-1] < 0 else 0.0 - long
        size = plain_dot(across, across)
        if 0 < size:
            by = 2.0 / size
            for j in range(k + 1):
                there = plain_dot(cols[j], across)
                cols[j] = scaled_onto(cols[j][:left], 0.0 - by * there, across) + cols[j][left:]
    return [col[max(height - len(cols), 0) :] for col in cols]


def exact_by_definition(x, count):
    """What `exactly` in `reduction/specs/Lib.antt` says, step by step. This is for fewer than 256 columns."""
    count_of_rows, width = len(x), len(x[0])
    means = [plain_sum(column) / count_of_rows for column in zip(*x)]
    blocks = [x[at : at + 1024] for at in range(0, count_of_rows + 1, 1024)]
    parts = [triangle_by_definition([[row[j] - means[j] for row in block] for j in range(width)]) for block in blocks]
    cols = triangle_by_definition([[value for part in parts for value in part[j]] for j in range(width)])
    turns = [[float(i == j) for j in range(width)] for i in range(width)]
    for _ in range(60):
        moved = False
        for p in range(width):
            for q in range(p + 1, width):
                a, b, both = plain_dot(cols[p], cols[p]), plain_dot(cols[q], cols[q]), plain_dot(cols[p], cols[q])
                if 2.0**-960 < a and 2.0**-960 < b and 2.0**-50 * (math.sqrt(a) * math.sqrt(b)) < abs(both):
                    half = (b - a) / (2.0 * both)
                    root = math.sqrt(half * half + 1.0)
                    slope = 1.0 / (half - root if half < 0 else half + root)
                    cosine = 1.0 / math.sqrt(slope * slope + 1.0)
                    sine, moved = cosine * slope, True
                    for rows in (cols, turns):
                        rows[p], rows[q] = mixed(cosine, rows[p], 0.0 - sine, rows[q]), mixed(sine, rows[p], cosine, rows[q])
        if not moved:
            break
    return chosen_directions([plain_dot(col, col) for col in cols], turns, count, count_of_rows), means


@pytest.mark.parametrize("exact", [False, True])
def test_the_definition_to_the_bit(exact):
    rng = np.random.default_rng(6)
    cases = []
    for width in [*range(1, 14), 17, 24]:
        for kind in range(4):
            x = rng.normal(size=(int(rng.integers(2, 30)), width)) * 10.0 ** rng.integers(-3, 4)
            if kind == 1:
                x = np.round(x / np.abs(x).max() * 3)
            if kind == 2:
                x = x[:, :1] @ rng.normal(size=(1, width))
            cases.append((x, x[:4], int(rng.integers(1, width + 1))))
    if exact:
        cases += [(x, x[:2], 2) for x in (rng.normal(size=(height, 3)) for height in (1023, 1024, 1025, 2048, 2500))]
    for (x, points, count), line in zip(cases, run([principal(*case, exact=exact) for case in cases])):
        variances, total, directions, there, _ = read(line, x, points)
        expected, means = (exact_by_definition if exact else principal_by_definition)(x.tolist(), count)
        same_bits(variances, expected[0])
        same_bits(total, expected[1])
        same_bits(directions.ravel(), np.ravel(expected[2]))
        same_bits(there.ravel(), [plain_dot(line, point) + (0.0 - plain_dot(line, means)) for point in points for line in expected[2]])


@pytest.mark.parametrize("exact", [0, 1])
def test_wild_tables_survive(exact):
    rng = np.random.default_rng(3)
    requests = []
    for _ in range(60):
        width = int(rng.integers(0, 6))
        rows = ragged(rng, wild(rng, int(rng.integers(0, 12)), width), width)
        requests.append(f"principal {exact} 1 3 {width} {matrix(rows)} {matrix(rows[:3])}")
    assert len(run(requests)) == len(requests)


def kmeans(x, clusters, tries, seed, threads=1):
    return f"random_kmeans {clusters} 300 {tries} {seed} {threads} {x.shape[1]} {matrix(x)}"


def starts_by_definition(rows, clusters, tries, seed):
    """What `spread_starts` in `seeding/specs/Lib.antt` says, step by step."""
    random = np.random.RandomState(seed)
    chosen = [rows[random.randint(len(rows)) if len(rows) > 1 else 0]]
    near = [plain_distance(row, chosen[0]) for row in rows]
    for _ in range(clusters - 1):
        best = None
        for _ in range(max(tries, 1)):
            limit = random.random_sample() * plain_sum(near)
            total, place = 0.0, 0
            for place, gap in enumerate(near):
                total += gap
                if limit < total:
                    break
            gaps = [gap if gap < old else old for gap, old in zip([plain_distance(row, rows[place]) for row in rows], near)]
            if best is None or plain_sum(gaps) < best[0]:
                best = plain_sum(gaps), gaps, place
        near = best[1]
        chosen.append(rows[best[2]])
    return chosen


@pytest.mark.parametrize("tries", range(1, 10))
def test_starts_by_their_definition_to_the_bit(tries):
    """For each number of tries, since four at a time go another way than what is left over. The same goes for the rows."""
    rng = np.random.default_rng(tries)
    cases = []
    for height in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 16, 30]:
        for kind in range(3):
            width = int(rng.integers(1, 11))
            rows = rng.normal(size=(height, width)).tolist()
            if kind == 1:
                rows = rng.integers(0, 2, size=(height, width)).astype(float).tolist()
            if kind == 2:
                rows = ragged(rng, wild(rng, height, width), width)
            cases.append((rows, width, int(rng.integers(1, 8)), int(rng.integers(0, 2**32)), int(rng.choice([1, 3]))))
    requests = [f"random_kmeans {clusters} 0 {tries} {seed} {threads} {width} {matrix(rows)}" for rows, width, clusters, seed, threads in cases]
    for (rows, width, clusters, seed, _), line in zip(cases, run(requests)):
        with np.errstate(all="ignore"):
            expected = [value for center in starts_by_definition(rows, clusters, tries, seed) for value in center]
        same_bits([of_word(word) for word in line.split()[: len(expected)]], expected)


def inertia(line, x, clusters):
    centers = floats(" ".join(line.split()[: clusters * x.shape[1]])).reshape(clusters, -1)
    return ((x[:, None] - centers) ** 2).sum(2).min(1).sum()


def test_spread_starts():
    """The starts differ from scikit-learn's, since the random numbers do. They have to be as good."""
    x, _ = make_blobs(600, 2, centers=12, cluster_std=0.4, center_box=(-30, 30), random_state=5)
    best = KMeans(12, n_init=20, random_state=0).fit(x).inertia_
    seeds = range(30)
    ours = [inertia(line, x, 12) for line in run([kmeans(x, 12, 4, seed) for seed in seeds])]
    random = [inertia(line, x, 12) for line in run([kmeans(x, 12, 0, seed) for seed in seeds])]
    theirs = [KMeans(12, n_init=1, random_state=seed).fit(x).inertia_ for seed in seeds]
    assert min(ours) <= best * (1 + 1e-9)
    assert np.mean(ours) < 1.25 * np.mean(theirs)
    assert np.mean(ours) < 0.5 * np.mean(random)


def test_spread_starts_do_not_depend_on_threads():
    x = np.random.default_rng(4).normal(size=(9000, 3))
    one, four = run([kmeans(x, 5, 3, 7), kmeans(x, 5, 3, 7, threads=4)])
    assert one == four


def test_more_clusters_than_places():
    x = np.repeat([[1.0, 2.0], [3.0, 4.0]], 5, axis=0)
    line = run([kmeans(x, 4, 2, 0)])[0]
    assert inertia(line, x, 4) == 0
