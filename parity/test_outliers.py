"""Isolation forests and local outlier factors, against scikit-learn and against plain Python."""

import math

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor

from harness import SPECIAL, close, floats, matrix, run

DATA = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "diabetes": load_diabetes, "digits": load_digits}
WORDS = 2 ** 64


def line_words(most):
    return "1 0" if most is None else f"0 {most}"


def isolate(rows, points=None, trees=100, sample=256, most=None, seed=0, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return f"isolate {trees} {sample} {line_words(most)} {seed} {threads} {width} {matrix(rows)} {matrix(rows if points is None else points)}"


def local(rows, points=(), k=20, most=None, threads=2):
    return f"local {k} {line_words(most)} {threads} {matrix(rows)} {matrix(points)}"


def parted(line):
    flags, *words = line.split()
    return np.array([flag == "1" for flag in flags]), floats(" ".join(words))


# ---- Isolation forests

def mix(x):
    x = (x ^ (x >> 30)) * 13787848793156543929 % WORDS
    x = (x ^ (x >> 27)) * 10723151780598845931 % WORDS
    return x ^ (x >> 31)


def after(key, step):
    return mix((key + step) % WORDS)


def draw(order, base, i):
    other = i + after(base, i) % (len(order) - i)
    order[i], order[other] = order[other], order[i]


def cuts_for(size):
    return 0.0 if size < 2 else 1.0 if size == 2 else 2 * (math.log(size - 1) + 0.5772156649015329) - 2 * (size - 1) / size


def cuts_to(rows, point, key, level, depth):
    """How many cuts of a tree a point goes through, and about how many more there would be."""
    if depth == 0 or len(rows) < 2:
        return level + cuts_for(len(rows))
    order = list(range(len(point)))
    for i in range(len(order)):
        draw(order, after(key, 3), i)
        j = order[i]
        low, high = min(row[j] for row in rows), max(row[j] for row in rows)
        if low < high:
            at = low + (high - low) * ((after(after(key, 4), j) >> 11) / 2 ** 53)
            at = at if low <= at < high else low
            is_low = point[j] <= at
            return cuts_to([row for row in rows if (row[j] <= at) == is_low], point, after(key, 1 if is_low else 2), level + 1, depth - 1)
    return level + cuts_for(len(rows))


def isolation(rows, point, trees, sample, seed):
    size = min(sample, len(rows))
    total = 0.0
    for i in range(trees):
        key = after(mix(seed), i)
        order = list(range(len(rows)))
        for place in range(size):
            draw(order, after(key, 5), place)
        total += cuts_to([rows[place] for place in order[:size]], point, key, 0, math.ceil(math.log2(size))) / cuts_for(size)
    return 2 ** (-total / trees)


def test_isolation_by_its_definition():
    requests, expected = [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        rows = rng.normal(size=(int(rng.integers(2, 40)), int(rng.integers(1, 5)))).round(int(rng.integers(0, 4))) + 0.0
        points = np.vstack([rows[:5], rng.normal(size=(5, rows.shape[1])) * 3])
        trees, sample = int(rng.integers(1, 8)), int(rng.integers(2, 50))
        requests.append(isolate(rows, points, trees, sample, seed=seed, threads=1 + seed % 3))
        expected.append([isolation(rows.tolist(), point, trees, sample, seed) for point in points.tolist()])
    for line, there in zip(run(requests), expected):
        close(parted(line)[1], there, rtol=1e-12)


@pytest.mark.parametrize("name", DATA)
def test_isolation_is_like_that_of_scikit_learn(name):
    """The random numbers differ. With many trees, what they add up to doesn't."""
    rows = DATA[name](return_X_y=True)[0]
    theirs = IsolationForest(n_estimators=1500, random_state=0, n_jobs=4).fit(rows)
    flags, scores = parted(run([isolate(rows, trees=1500, threads=4)])[0])
    there = -theirs.score_samples(rows)
    assert np.abs(scores - there).max() < 0.02
    assert abs(scores.mean() - there.mean()) < 0.003
    sure = np.abs(there - 0.5) > 0.02
    assert (flags[sure] == (theirs.predict(rows) == -1)[sure]).all()


def test_isolation_finds_planted_outliers():
    rng = np.random.default_rng(0)
    rows = np.vstack([rng.normal(size=(500, 4)), rng.uniform(-8, 8, size=(20, 4))])
    truth = np.arange(520) >= 500
    lines = run([isolate(rows, most=20, threads=threads) for threads in (1, 3)] + [isolate(rows, most=20, seed=1), isolate(rows, most=0)])
    assert lines[0] == lines[1] != lines[2]
    flags, scores = parted(lines[0])
    assert roc_auc_score(truth, scores) > 0.99
    # The line goes through the least of the 20 greatest scores.
    assert flags.sum() == 20 and scores[flags].min() > scores[~flags].max()
    assert not parted(lines[3])[0].any()


def test_isolation_edges():
    rows = np.ones((30, 2))
    answers = run([isolate(rows), isolate([[]] * 5, [[]], width=0), isolate([[1.0]], [[1.0], [2.0]]), isolate(rows, sample=1)])
    for line in answers:
        flags, scores = parted(line)
        assert not flags.any()
        close(scores, np.full(len(scores), 0.5), rtol=1e-15)
    assert run([isolate([], width=2), isolate(rows, trees=0), isolate(rows, sample=0)]) == ["none"] * 3
    # A row that is too short has zeros at the end.
    one, two = run([isolate([[1.0], [2.0, 3.0], [4.0, 5.0]], width=2), isolate([[1.0, 0.0], [2.0, 3.0], [4.0, 5.0]])])
    assert one == two
    rng = np.random.default_rng(1)
    for line in run([isolate(rng.choice(SPECIAL, size=(12, 2)), trees=5, most=seed % 3, seed=seed) for seed in range(40)]):
        scores = parted(line)[1]
        assert ((0 <= scores) & (scores <= 1)).all()


# ---- Local outlier factors

def test_local_factors_against_scikit_learn():
    requests, expected = [], []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        rows = rng.normal(size=(int(rng.integers(2, 300)), int(rng.integers(1, 7)))) * 10.0 ** rng.integers(-3, 4)
        points = np.vstack([rows[:10], rng.normal(size=(20, rows.shape[1])) * 3])
        k = int(rng.integers(1, 30))
        most = int(rng.integers(0, 5)) if seed % 2 else None
        requests.append(local(rows, points, k, most, 1 + seed % 3))
        model, new = LocalOutlierFactor(min(k, len(rows) - 1)), LocalOutlierFactor(min(k, len(rows) - 1), novelty=True)
        model.fit(rows)
        there = -np.concatenate([model.negative_outlier_factor_, new.fit(rows).score_samples(points)])
        bar = 1.5 if most is None else np.sort(there[:len(rows)])[-min(most, len(rows))] if most else math.inf
        flags = there > bar if most is None else there >= bar * (1 - 1e-12)
        expected.append((there, flags))
    for line, (there, flags) in zip(run(requests), expected):
        found = parted(line)
        close(found[1], there, rtol=1e-9)
        assert (found[0] == flags).all()


@pytest.mark.parametrize("name", DATA)
def test_local_factors_of_real_data(name):
    rows = DATA[name](return_X_y=True)[0]
    # Where neighbors are equally far, scikit-learn takes any of them. A little noise parts them.
    rows = rows + np.random.default_rng(0).normal(size=rows.shape) * 1e-4 * rows.std()
    flags, factors = parted(run([local(rows)])[0])
    model = LocalOutlierFactor()
    assert (flags == (model.fit_predict(rows) == -1)).all()
    close(factors, -model.negative_outlier_factor_, rtol=1e-8)


def test_ties_by_the_definition():
    """Of equally near rows, it takes the first."""
    requests, expected = [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        rows, k = rng.integers(0, 4, size=(int(rng.integers(2, 25)), 2)).astype(float), int(rng.integers(1, 6))
        gaps = np.sqrt(((rows[:, None] - rows[None]) ** 2).sum(axis=2))
        near = [sorted((gap, j) for j, gap in enumerate(line) if j != i)[:k] for i, line in enumerate(gaps)]
        ends = [some[-1][0] for some in near]
        densities = np.array([1 / (np.mean([max(gap, ends[j]) for gap, j in some]) + 1e-10) for some in near])
        requests.append(local(rows, k=k))
        expected.append([np.mean([densities[j] for _, j in some]) / density for some, density in zip(near, densities)])
    for line, there in zip(run(requests), expected):
        close(parted(line)[1], there, rtol=1e-11)


def test_local_edges():
    assert run([local([]), local([[1.0]])]) == ["none", "none"]
    flags, factors = parted(run([local(np.ones((9, 2)), k=3)])[0])
    assert not flags.any() and (factors == 1).all()
    # 0 neighbors is like 1.
    rows = np.random.default_rng(3).normal(size=(20, 2))
    assert run([local(rows, k=0)]) == run([local(rows, k=1)])
    rng = np.random.default_rng(1)
    for line in run([local(rng.choice(SPECIAL, size=(7, 2)), rng.choice(SPECIAL, size=(4, 2)), 1 + seed % 4) for seed in range(40)]):
        assert len(parted(line)[0]) == len(parted(line)[1]) == 11
