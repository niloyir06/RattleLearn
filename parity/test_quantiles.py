"""Lines below which a share of the targets lies, against scikit-learn, which solves the same linear program exactly."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.linear_model import QuantileRegressor

from harness import SPECIAL, close, floats, matrix, run, to_word, vector


def split(rows, targets, quantile=0.5, alpha=0.0, weights=(), points=(), rounds=100, tolerance=1e-10, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return (f"quantile {to_word(quantile)} {to_word(alpha)} {rounds} {to_word(tolerance)} {threads} {width} {matrix(rows)} {vector(targets)} "
            f"{vector(weights)} {matrix(points)}")


def loss(rows, targets, quantile, alpha, weights, found):
    gaps = targets - rows @ found[:-1] - found[-1]
    return (weights * np.where(gaps > 0, quantile * gaps, (quantile - 1) * gaps)).sum() + alpha * weights.sum() * np.abs(found[:-1]).sum()


def compare(line, rows, targets, quantile, alpha, weights, points, is_only=True, tolerance=1e-10):
    found, answers = np.split(floats(line), [rows.shape[1] + 1])
    close(answers, points @ found[:-1] + found[-1], rtol=1e-9, atol=1e-9 * np.abs(targets).max())
    model = QuantileRegressor(quantile=quantile, alpha=alpha).fit(rows, targets, sample_weight=weights)
    result = np.append(model.coef_, model.intercept_)
    ours, theirs = (loss(rows, targets, quantile, alpha, weights, one) for one in (found, result))
    level = loss(rows, targets, quantile, alpha, weights, np.append(np.zeros(rows.shape[1]), np.average(targets, weights=weights)))
    # No line is better by more than the tolerance times the loss of a level one. Theirs has a tolerance of 1e-7.
    assert ours <= theirs + 1.1 * tolerance * level and theirs <= ours + 1e-6 * level
    if is_only:
        close(found, result, rtol=1e-5, atol=1e-5 * np.abs(targets).max())


def test_against_scikit_learn():
    data = []
    for seed in range(90):
        rng = np.random.default_rng(seed)
        n, width = int(rng.integers(30, 700)), int(rng.integers(1, 8))
        rows = rng.normal(size=(n, width)) + rng.integers(0, 3, width)
        targets = (rows @ rng.normal(size=width) + rng.standard_t(1 + seed % 4, size=n)) * 10.0 ** (seed % 3)
        weights = rng.random(n) + 0.1 if seed % 2 else np.ones(n)
        if seed % 4 == 3:
            weights[rng.random(n) < 0.3] = 0
        data.append((rows, targets, [0.5, 0.1, 0.9, 0.33, 0.99][seed % 5], [0.0, 0.01, 0.3][seed % 3], weights))
    lines = run([split(*one, points=one[0][:4], threads=1 + i % 3) for i, one in enumerate(data)])
    for line, one in zip(lines, data):
        compare(line, *one, one[0][:4])


def test_ties():
    """With whole numbers many lines are equally good, so only the loss has to agree."""
    data = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        rows = rng.integers(0, 4, size=(int(rng.integers(3, 200)), int(rng.integers(1, 4)))).astype(float)
        targets = rng.integers(0, 5, len(rows)).astype(float)
        data.append((rows, targets, [0.5, 0.25, 0.8][seed % 3], [0.0, 0.1][seed % 2], np.ones(len(rows))))
    failed = 0
    for line, one in zip(run([split(*one, points=one[0][:2]) for one in data]), data):
        if line == "none":
            failed += 1
        else:
            compare(line, *one, one[0][:2], is_only=False)
    assert failed == 0


REAL = {
    "diabetes": lambda: load_diabetes(return_X_y=True),
    "wine": lambda: (load_wine().data[:, :-1], load_wine().data[:, -1]),
    "iris": lambda: (load_iris().data[:, :-1], load_iris().data[:, -1]),
    "cancer": lambda: (load_breast_cancer().data[:, 1:10], load_breast_cancer().data[:, 0]),
}


@pytest.mark.parametrize("name", REAL)
def test_real_data(name):
    rows, targets = REAL[name]()
    rows = (rows - rows.mean(axis=0)) / rows.std(axis=0)
    ways = [(quantile, alpha) for quantile in (0.1, 0.5, 0.9) for alpha in (0.0, 0.05)]
    for line, (quantile, alpha) in zip(run([split(rows, targets, *way, points=rows) for way in ways]), ways):
        compare(line, rows, targets, quantile, alpha, np.ones(len(rows)), rows, is_only=False)
        if alpha == 0:
            below = (targets < floats(line)[rows.shape[1] + 1:] - 1e-6 * targets.std()).mean()
            assert below <= quantile <= below + (rows.shape[1] + 20) / len(rows)


def test_columns_that_depend_on_others():
    """There are lines then too, just more than one."""
    rng = np.random.default_rng(5)
    rows, targets = rng.normal(size=(80, 2)), rng.normal(size=80)
    data = [np.c_[rows, more] for more in (rows[:, 0], np.zeros(80), np.full(80, 3.0), rows.sum(axis=1))]
    ways = [(quantile, alpha) for quantile in (0.3, 0.5) for alpha in (0.0, 0.05)]
    for some in data:
        answers = targets[:len(some)]
        for way, line in zip(ways, run([split(some, answers, *way, points=some) for way in ways])):
            compare(line, some, answers, *way, np.ones(len(some)), some, is_only=False)


def test_more_columns_than_rows():
    """A penalty leaves one line, but with a coarser tolerance. Without a penalty all targets can be met exactly in many ways.
    Then the matrix of each round says nothing, and there is no model, where scikit-learn takes one of the ways."""
    rng = np.random.default_rng(6)
    data = [(rng.normal(size=(n, n + more)), rng.normal(size=n)) for n in (5, 8, 11) for more in (0, 1, 4)]
    for (rows, targets), line in zip(data, run([split(*one, 0.3, 0.05, points=one[0], tolerance=1e-6) for one in data])):
        compare(line, rows, targets, 0.3, 0.05, np.ones(len(rows)), rows, is_only=False, tolerance=1e-6)
    assert run([split(rows, targets) for rows, targets in data if rows.shape[1] > len(rows)]) == ["none"] * 6


def test_simple_lines():
    # Without columns, the median. A line through all targets has no loss at all.
    answers = run([split([[]] * 5, [1.0, 7.0, 3.0, 100.0, 2.0], width=0), split([[0.0], [1.0], [2.0]], [1.0, 3.0, 5.0]),
                   split([[0.0], [1.0], [2.0]], [4.0, 4.0, 4.0]), split([[1.0], [2.0], [5.0]], [1.0, 2.0, 9.0], alpha=1e6)])
    close(floats(answers[0]), [3.0], rtol=1e-7)
    close(floats(answers[1]), [2.0, 1.0], atol=1e-7)
    close(floats(answers[2]), [0.0, 4.0], atol=1e-12)
    close(floats(answers[3]), [0.0, 2.0], atol=1e-5)
    # A row that is too short has zeros at the end.
    targets = [1.0, 2.0, 4.0, 3.0, 9.0]
    one, two = run([split([[1.0], [2.0, 3.0], [4.0, 5.0], [1.0, 7.0], [3.0]], targets, width=2),
                    split([[1.0, 0.0], [2.0, 3.0], [4.0, 5.0], [1.0, 7.0], [3.0, 0.0]], targets)])
    assert one == two != "none"


def test_rows_without_weight_dont_count():
    rng = np.random.default_rng(1)
    rows, weights = rng.normal(size=(300, 3)), rng.integers(0, 3, 300).astype(float)
    targets = rows[:, 0] + rng.normal(size=300)
    lines = run([split(rows, targets, 0.3, 0.01, weights), split(rows[weights > 0], targets[weights > 0], 0.3, 0.01, weights[weights > 0])])
    assert lines[0] == lines[1] != "none"


def test_threads_change_nothing():
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(9000, 4))
    targets = rows[:, 0] + rng.normal(size=9000)
    answers = run([split(rows, targets, 0.7, threads=threads) for threads in (0, 1, 2, 5)])
    assert len(set(answers)) == 1 and answers[0] != "none"


def test_impossible_lines():
    rows, some = [[0.0], [1.0], [2.0], [4.0]], [1.0, 2.0, 5.0, 3.0]
    none = [
        split(rows, some[:3]), split([], [], width=2), split(rows, [1.0, np.nan, 2.0, 3.0]), split([[0.0], [np.nan], [1.0], [2.0]], some),
        split([[0.0], [np.inf], [1.0], [2.0]], some), split(rows, some, weights=[1.0, -1.0, 1.0, 1.0]), split(rows, some, weights=[0.0] * 4),
        split(rows, some, weights=[1.0] * 3), split(rows, some, rounds=0), split(rows, some, quantile=1.5), split(rows, some, quantile=-0.5),
        split(rows, some, quantile=np.nan), split(rows, some, alpha=np.nan), split(rows, some, alpha=-1.0),
    ]
    assert run(none) == ["none"] * len(none)


def test_wild_numbers():
    rng = np.random.default_rng(3)
    requests = [split(rng.choice(SPECIAL, size=(6, 2)), rng.choice(SPECIAL, size=6), rng.random(), seed % 2, rounds=30) for seed in range(80)]
    assert len(run(requests)) == 80
