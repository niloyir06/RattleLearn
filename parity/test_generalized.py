"""Lines with a logarithm, and lines that don't mind outliers, against scikit-learn and against the slope by NumPy."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.linear_model import GammaRegressor, HuberRegressor, PoissonRegressor, TweedieRegressor

from harness import SPECIAL, close, floats, matrix, run, to_word, vector


def curve(rows, targets, family="poisson", alpha=1.0, weights=(), points=(), rounds=100, tolerance=1e-10, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return (f"curve {family} {to_word(alpha)} {rounds} {to_word(tolerance)} {threads} {width} {matrix(rows)} {vector(targets)} "
            f"{vector(weights)} {matrix(points)}")


def steady(rows, targets, edge=1.35, alpha=1e-4, weights=(), points=(), rounds=200, tolerance=1e-8, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return (f"steady {to_word(edge)} {to_word(alpha)} {rounds} {to_word(tolerance)} {threads} {width} {matrix(rows)} {vector(targets)} "
            f"{vector(weights)} {matrix(points)}")


def their_curve(family, alpha):
    options = {"alpha": alpha, "solver": "newton-cholesky", "tol": 1e-10, "max_iter": 1000}
    if family == "poisson":
        return PoissonRegressor(**options)
    return GammaRegressor(**options) if family == "gamma" else TweedieRegressor(power=float(family), link="log", **options)


def curve_slope(rows, targets, family, alpha, weights, found):
    power = {"poisson": 1.0, "gamma": 2.0}.get(family) or float(family)
    heights = rows @ found[:-1] + found[-1]
    falls = weights * (targets * np.exp((1 - power) * heights) - np.exp((2 - power) * heights)) / weights.sum()
    return np.append(rows.T @ falls - alpha * found[:-1], falls.sum())


def drawn(rng, family, means):
    if family == "poisson":
        return rng.poisson(means).astype(float)
    amounts = rng.gamma(2.0, means / 2)
    return amounts if family == "gamma" else amounts * (rng.random(len(means)) < 0.6)


@pytest.mark.parametrize("family", ["poisson", "gamma", "1.5", "1.1", "1.9"])
def test_curves_against_scikit_learn(family):
    requests, expected = [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n, width = int(rng.integers(5, 700)), int(rng.integers(1, 8))
        rows = rng.normal(size=(n, width)) * 10.0 ** rng.integers(-1, 2, width) + rng.integers(0, 3, width)
        means = np.exp(rng.normal() + (rows - rows.mean(axis=0)) / rows.std(axis=0) @ rng.normal(size=width) * 0.4)
        targets = drawn(rng, family, means)
        targets[0] = 1.0
        weights = rng.integers(0, 4, n) + 0.5 * (seed % 2) if seed % 3 else ()
        if len(weights):
            weights[0] = 1.0
        alpha = [1.0, 0.01, 0.0][seed % 3] if n > 50 else 1.0
        points = rng.normal(size=(5, width))
        requests.append(curve(rows, targets, family, alpha, weights, points, threads=1 + seed % 3))
        expected.append((rows, targets, alpha, np.asarray(weights) if len(weights) else np.ones(n), points))
    for line, (rows, targets, alpha, weights, points) in zip(run(requests), expected):
        found, answers = np.split(floats(line), [rows.shape[1] + 1])
        assert np.abs(curve_slope(rows, targets, family, alpha, weights, found)).max() < 1e-9
        close(answers, np.exp(points @ found[:-1] + found[-1]), rtol=1e-12)
        there = their_curve(family, alpha).fit(rows, targets, sample_weight=weights)
        close(found, np.append(there.coef_, there.intercept_), rtol=1e-6, atol=1e-7)


REAL = {
    "diabetes": lambda: load_diabetes(return_X_y=True),
    "wine": lambda: (load_wine().data[:, :-1], load_wine().data[:, -1]),
    "iris": lambda: (load_iris().data[:, :-1], load_iris().data[:, -1]),
    "cancer": lambda: (load_breast_cancer().data[:, 1:10], load_breast_cancer().data[:, 0]),
}


@pytest.mark.parametrize("name", REAL)
def test_curves_of_real_data(name):
    rows, targets = REAL[name]()
    families = ["poisson", "gamma", "1.5"]
    for alpha in (1.0, 1e-3):
        for family, line in zip(families, run([curve(rows, targets, family, alpha, points=rows) for family in families])):
            there = their_curve(family, alpha).fit(rows, targets)
            found, answers = np.split(floats(line), [rows.shape[1] + 1])
            assert np.abs(curve_slope(rows, targets, family, alpha, np.ones(len(rows)), found)).max() < 1e-8
            close(answers, there.predict(rows), rtol=1e-6)


def test_weights_count_like_copies():
    rng = np.random.default_rng(1)
    rows, weights = rng.normal(size=(300, 3)), rng.integers(0, 4, 300)
    targets = rng.poisson(np.exp(rows[:, 0])).astype(float)
    again = np.repeat(np.arange(300), weights)
    for make in (curve, steady):
        one, two = run([make(rows, targets, weights=weights.astype(float)), make(rows[again], targets[again])])
        close(floats(one), floats(two), rtol=1e-7, atol=1e-8)


def test_a_useless_sample():
    """With many rows it starts at the fit of each tenth one here. That has none if all their targets are 0, or it is far off."""
    rng = np.random.default_rng(4)
    rows = np.sort(rng.normal(size=(640, 1)), axis=0)
    targets = rng.poisson(np.exp(rows[:, 0])) + 1.0
    for some in (np.zeros(64), np.exp(-3 * rows[::10, 0])):
        targets[::10] = some
        found = floats(run([curve(rows, targets)])[0])
        there = their_curve("poisson", 1.0).fit(rows, targets)
        close(found, np.append(there.coef_, there.intercept_), rtol=1e-6)


def test_threads_change_nothing():
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(9000, 4))
    targets = rng.poisson(np.exp(rows[:, 0])).astype(float)
    for make in (curve, steady):
        answers = run([make(rows, targets, threads=threads) for threads in (0, 1, 2, 5)])
        assert len(set(answers)) == 1 and answers[0] != "none"


def test_impossible_curves():
    rows, some = [[0.0], [1.0], [2.0]], [1.0, 2.0, 3.0]
    none = [
        curve(rows, [1.0, -1.0, 2.0]), curve(rows, [1.0, 0.0, 2.0], "gamma"), curve(rows, [1.0, -1.0, 2.0], "1.5"),
        curve(rows, [1.0, np.nan, 2.0]), curve(rows, [1.0, np.inf, 2.0]), curve([[0.0], [np.nan], [1.0]], some),
        curve([[0.0], [np.inf], [1.0]], some), curve(rows, some, "1"), curve(rows, some, "2"), curve(rows, some, "0"),
        curve(rows, some[:2]), curve([], [], width=2), curve(rows, some, rounds=0), curve(rows, some, weights=[1.0, -1.0, 1.0]),
        curve(rows, some, weights=[0.0] * 3), curve(rows, some, weights=[1.0] * 2), curve(rows, some, alpha=np.nan),
        # The best line for nothing but zeros is infinitely far down.
        curve(rows, [0.0, 0.0, 0.0]),
        steady(rows, some[:2]), steady([], [], width=2), steady(rows, [1.0, np.nan, 2.0]), steady([[0.0], [np.nan], [1.0]], some),
        steady(rows, some, weights=[-1.0, 1.0, 1.0]), steady(rows, some, rounds=0),
        # The line goes through all targets, so the best scale is 0.
        steady(rows, [2.0, 2.0, 2.0]), steady(rows, some, alpha=0.0),
    ]
    assert run(none) == ["none"] * len(none)


def test_simple_curves():
    # Without columns, or with one that never changes, the answer is the mean.
    answers = run([curve([[]] * 3, [1.0, 2.0, 6.0], points=[[]], width=0), curve([[5.0]] * 3, [1.0, 2.0, 6.0], points=[[5.0]]),
                   curve([[5.0]] * 3, [1.0, 2.0, 6.0], "gamma", points=[[5.0]])])
    for line in answers:
        close(floats(line)[-1:], [3.0], rtol=1e-9)
    # A row that is too short has zeros at the end.
    targets = [1.0, 2.0, 4.0, 3.0]
    for make in (curve, steady):
        one, two = run([make([[1.0], [2.0, 3.0], [4.0, 5.0], [1.0, 7.0]], targets, width=2, alpha=0.5),
                        make([[1.0, 0.0], [2.0, 3.0], [4.0, 5.0], [1.0, 7.0]], targets, alpha=0.5)])
        assert one == two


def test_wild_numbers():
    rng = np.random.default_rng(3)
    requests = []
    for seed in range(60):
        rows, targets = rng.choice(SPECIAL, size=(6, 2)), np.abs(rng.choice(SPECIAL, size=6))
        requests += [curve(rows, targets, ["poisson", "gamma", "1.5"][seed % 3], rounds=50), steady(rows, targets, rounds=50)]
    assert len(run(requests)) == 120


# ---- The loss of Huber

def huber_loss(rows, targets, edge, alpha, weights, found):
    *line, height, scale = found
    gaps = np.abs(targets - rows @ line - height)
    near = gaps <= edge * scale
    each = np.where(near, gaps ** 2 / scale, 2 * edge * gaps - edge ** 2 * scale)
    return (weights * (scale + each)).sum() + alpha * (np.array(line) ** 2).sum()


def huber_slope(rows, targets, edge, alpha, weights, found):
    line, height, scale = found[:-2], found[-2], found[-1]
    held = np.clip((targets - rows @ line - height) / scale, -edge, edge)
    return np.concatenate([rows.T @ (weights * 2 * held) - 2 * alpha * line, [(weights * 2 * held).sum(), (weights * (held ** 2 - 1)).sum()]])


def huber_data(seed):
    rng = np.random.default_rng(seed)
    n, width = int(rng.integers(20, 700)), int(rng.integers(1, 7))
    rows = rng.normal(size=(n, width)) + rng.integers(0, 3, width)
    targets = (rows @ rng.normal(size=width) + rng.standard_t(1 + seed % 4, size=n)) * 10.0 ** (seed % 3) + 3
    weights = rng.integers(0, 4, n).astype(float) if seed % 2 else np.ones(n)
    return rows, targets, 1.05 + rng.random() * 2, [1e-4, 1.0, 0.0][seed % 3], weights


def test_huber_against_scikit_learn():
    data = [huber_data(seed) for seed in range(60)]
    lines = run([steady(rows, targets, edge, alpha, weights, rows[:4], threads=1 + i % 3) for i, (rows, targets, edge, alpha, weights) in enumerate(data)])
    for line, (rows, targets, edge, alpha, weights) in zip(lines, data):
        found, answers = np.split(floats(line), [rows.shape[1] + 2])
        assert np.abs(huber_slope(rows, targets, edge, alpha, weights, found)).max() < 1e-6
        close(answers, rows[:4] @ found[:-2] + found[-2], rtol=1e-11)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            there = HuberRegressor(epsilon=edge, alpha=alpha, max_iter=20000, tol=1e-9).fit(rows, targets, sample_weight=weights)
        result = np.concatenate([there.coef_, [there.intercept_, there.scale_]])
        # Nothing is better, and scikit-learn isn't far from it. Its solver stops earlier.
        best, near = (huber_loss(rows, targets, edge, alpha, weights, one) for one in (found, result))
        assert best <= near * (1 + 1e-12) and near <= best * (1 + 1e-6)
        close(found, result, rtol=1e-3, atol=1e-3 * np.abs(targets).std())


@pytest.mark.parametrize("name", REAL)
def test_huber_of_real_data(name):
    rows, targets = REAL[name]()
    rows = (rows - rows.mean(axis=0)) / rows.std(axis=0)
    found = floats(run([steady(rows, targets, tolerance=1e-7)])[0])
    there = HuberRegressor(max_iter=20000, tol=1e-8).fit(rows, targets)
    result = np.concatenate([there.coef_, [there.intercept_, there.scale_]])
    ones = np.ones(len(rows))
    assert np.abs(huber_slope(rows, targets, 1.35, 1e-4, ones, found)).max() < 1e-6
    best, near = (huber_loss(rows, targets, 1.35, 1e-4, ones, one) for one in (found, result))
    assert best <= near * (1 + 1e-12) and near <= best * (1 + 1e-5)
