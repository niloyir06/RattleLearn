"""Ranks, bins and powers of columns, against scikit-learn and SciPy and against plain Python where those are less exact."""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.preprocessing import KBinsDiscretizer, PowerTransformer, QuantileTransformer

from harness import SPECIAL, close, floats, matrix, of_word, ragged, run, same_bits, to_word, vector, wild

DATA = {
    "iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "diabetes": load_diabetes, "digits": load_digits,
}


def ranks(rows, points, count=1000, normal=False, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return f"ranks {count} {int(normal)} {threads} {width} {matrix(rows)} {matrix(points)}"


def bins(rows, points, count=5, by_count=False, marks=False, width=None):
    width = len(rows[0]) if width is None else width
    return f"bins {count} {int(by_count)} {int(marks)} {width} {matrix(rows)} {matrix(points)}"


def powers(rows, points, scales=True, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return f"powers {int(scales)} {threads} {width} {matrix(rows)} {matrix(points)}"


def split_bins(line, width):
    words, borders = line.split(), []
    for _ in range(width):
        size = int(words[0])
        borders.append([of_word(word) for word in words[1:size + 1]])
        words = words[size + 1:]
    return borders, np.array([of_word(word) for word in words])


def tables():
    """Random columns of many shapes: spread out, skewed, with ties, constant, and with holes."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        size = int(rng.integers(2, 300))
        x = np.column_stack([
            rng.normal(size=size), rng.exponential(size=size), rng.integers(0, 5, size).astype(float), np.full(size, 2.5),
            np.where(rng.random(size) < 0.5, 0.0, rng.random(size)), rng.normal(size=size) * 1e6, rng.normal(size=size) * 1e-6 - 3,
        ])
        points = np.vstack([x[: size // 2], rng.normal(size=(20, 7)) * 2])
        yield rng, x, points


def test_normal_quantiles():
    rng = np.random.default_rng(0)
    chances = np.concatenate([rng.random(3000), 10.0 ** rng.uniform(-7, 0, 1000), 1 - 10.0 ** rng.uniform(-7, 0, 1000), [0.5, 0.075, 0.925]])
    chances = np.clip(chances, 1e-7, 1 - 1e-7)
    close(floats(run([f"normal-quantiles {vector(chances)}"])[0]), stats.norm.ppf(chances), rtol=2e-15, atol=1e-16)
    ends = floats(run([f"normal-quantiles {vector([0.0, -1.0, 1.0, 7.0, math.inf, -math.inf])}"])[0])
    close(ends, stats.norm.ppf([1e-7, 1e-7, 1 - 1e-7, 1 - 1e-7, 1 - 1e-7, 1e-7]), rtol=1e-14)


@pytest.mark.parametrize("normal", [False, True])
def test_ranks_against_scikit_learn(normal):
    requests, expected = [], []
    for rng, x, points in tables():
        x[rng.random(x.shape) < 0.1] = np.nan
        x[0], x[1, 3] = 2.5, 2.5
        count = int(rng.integers(2, 400))
        requests.append(ranks(x, points, count, normal))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = QuantileTransformer(n_quantiles=count, output_distribution="normal" if normal else "uniform", subsample=None).fit(x)
        there = model.transform(points)
        if normal:
            # Below and above all rows, scikit-learn ends a little further out. It also counts a number as past the ends if it
            # is within 1e-7 of them, whatever the scale of the column is, while here only the share counts.
            quantiles = model.quantiles_
            near = (np.abs(points - quantiles[0]) < 1.1e-7) | (np.abs(points - quantiles[-1]) < 1.1e-7)
            there = np.where(near & (points > quantiles[0]) & (points < quantiles[-1]), np.nan, there)
        expected.append(there)
    for line, there in zip(run(requests), expected):
        ours = floats(line).reshape(there.shape)
        known = ~np.isnan(there)
        # The shares are up to a rounding error of the slopes that NumPy divides first.
        close(ours[known], there[known], rtol=1e-7 if normal else 1e-9, atol=1e-7 if normal else 1e-12)


def exact_share(x, column, count):
    """The share in fractions, straight from the definition: quantiles, and lines between them."""
    xs, value = sorted(Fraction(float(one)) for one in column), Fraction(float(x))
    parts = count - 1
    knots = []
    for k in range(count):
        at = Fraction(k * (len(xs) - 1), parts)
        low = xs[math.floor(at)]
        high = xs[min(math.floor(at) + 1, len(xs) - 1)]
        knots.append((low + (high - low) * (at - math.floor(at)), Fraction(k, parts)))
    if value <= knots[0][0]:
        return 0
    if value >= knots[-1][0]:
        return 1
    same = [share for knot, share in knots if knot == value]
    if same:
        return (same[0] + same[-1]) / 2
    (a, p), (b, q) = max(knot for knot in knots if knot[0] < value), min(knot for knot in knots if knot[0] > value)
    return p + (q - p) * (value - a) / (b - a)


def test_ranks_against_fractions():
    requests, expected = [], []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        size, count = int(rng.integers(2, 30)), int(rng.integers(2, 12))
        x = rng.integers(0, 8, size=(size, 1)) / 2.0 if seed % 2 else rng.normal(size=(size, 1))
        points = np.concatenate([x, rng.normal(size=(10, 1)), rng.integers(0, 9, size=(9, 1)) / 2.0])
        requests.append(ranks(x, points, count))
        expected.append([float(exact_share(p, x[:, 0], min(count, size))) for p in points[:, 0]])
    for line, there in zip(run(requests), expected):
        close(floats(line), there, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("name", DATA)
def test_ranks_and_powers_on_real_data(name):
    rows = DATA[name](return_X_y=True)[0]
    model = QuantileTransformer(n_quantiles=100, subsample=None).fit(rows)
    ours, other, shaped = run([ranks(rows, rows, 100), ranks(rows, rows, 100, threads=1), powers(rows, rows, threads=3)])
    assert ours == other
    close(floats(ours).reshape(rows.shape), model.transform(rows), rtol=1e-9, atol=1e-12)
    found = floats(shaped)
    check_powers(rows, found[: rows.shape[1]], found[rows.shape[1]:].reshape(rows.shape), rows)


def height(x, power):
    """The logarithm of the likelihood, in more digits than a double has."""
    x = np.asarray(x, dtype=np.longdouble)
    power = np.longdouble(power)
    logs = np.log1p(np.abs(x))

    def raised(p, log):
        return log if p == 0 else np.expm1(p * log) / p
    y = np.where(x < 0, -raised(2 - power, logs), raised(power, logs))
    return -len(x) / 2 * np.log(np.var(y)) + (power - 1) * np.sum(np.sign(x) * logs)


def check_powers(rows, found, there, points):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = PowerTransformer().fit(rows)
    for j, (power, other) in enumerate(zip(found, model.lambdas_)):
        x = rows[~np.isnan(rows[:, j]), j]
        if len(set(x)) == 1:
            assert power == 1
            continue
        # Never less likely than scikit-learn's, up to the rounding of the sums. Near the top a small step hardly shows, so
        # the powers themselves agree to fewer digits, and most of all where the likelihood is flat.
        # Both only look at powers that can't overflow. If the best one is past these, they end at their bounds, which differ a bit.
        bound = 336 / np.log1p(20 * np.abs(x).max())
        if min(abs(power - end) for end in ([-bound, bound] if (x >= 0).all() else [2 - bound, 2 + bound if (x < 0).all() else bound])) < 1e-3:
            assert abs(power - other) < 0.01 * bound
            continue
        best = height(x, power)
        assert best >= height(x, other) - 1e-13 * abs(best), (j, power, other)
        step = 1e-5 * max(1, abs(power))
        assert best >= max(height(x, power - step), height(x, power + step)), (j, power)
        changed = stats.yeojohnson(points[:, j], power)
        base = stats.yeojohnson(x, power)
        if model._scaler.scale_[j] != 1.0:
            close(there[:, j], (changed - base.mean()) / base.std(), rtol=1e-7, atol=1e-7)


def test_powers_against_scikit_learn():
    requests, all_rows = [], []
    for rng, x, points in tables():
        if len(x) < 5:
            continue
        x[rng.random(x.shape) < 0.1] = np.nan
        x[:3] = np.arange(21.0).reshape(3, 7) / 7
        x[:, 3] = 2.5
        requests += [powers(x, points), powers(x, points, scales=False, threads=1)]
        all_rows.append((x, points))
    lines = iter(run(requests))
    for x, points in all_rows:
        scaled, plain = floats(next(lines)), floats(next(lines))
        same_bits(scaled[:7], plain[:7])
        check_powers(x, scaled[:7], scaled[7:].reshape(points.shape), points)
        for j in range(7):
            close(plain[7:].reshape(points.shape)[:, j], stats.yeojohnson(points[:, j], plain[j]), rtol=1e-9, atol=1e-300)


def test_the_power_that_made_the_data():
    """Numbers made from normal ones by the change's inverse need about the power that made them."""
    rng = np.random.default_rng(3)
    for power in (-1.0, 0.0, 0.5, 1.0, 1.5):
        z = rng.normal(size=20000) * 0.3
        with np.errstate(invalid="ignore"):
            x = np.where(z >= 0, np.expm1(z) if power == 0 else (power * z + 1) ** (1 / (power or 1)) - 1, 1 - (1 - (2 - power) * z) ** (1 / (2 - power)))
        x = x[np.isfinite(x) & ((z < 0) | (power * z + 1 > 0)) & ((z >= 0) | (1 - (2 - power) * z > 0))][:, None]
        found = floats(run([powers(x, x[:1])])[0])[0]
        assert abs(found - power) < 0.1, (found, power, len(x))


def test_powers_of_tiny_steps_keep_their_digits():
    """`(1 + x) ** p - 1` would lose all of a number like 1e-12. With a power of 1, nothing changes."""
    x = np.array([[2.0], [2.0]])
    points = np.array([[1e-12], [-1e-12], [1e-300], [0.0], [5.0], [-5.0], [1e10]])
    ours = floats(run([powers(x, points, scales=False)])[0])
    close(ours, [1.0, *points[:, 0]], rtol=3e-15, atol=0)


def counted_borders(column, count):
    """The borders between bins with equally many numbers: halfway between two of them where a share ends just there."""
    xs, borders = sorted(column), []
    for k in range(1, count):
        at = Fraction(k * len(xs), count)
        low = xs[int(at) - 1] if at.denominator == 1 else xs[math.floor(at)]
        borders.append((low + xs[math.floor(at)]) * 0.5)
    return [one for i, one in enumerate(borders) if one > ([xs[0]] + borders)[i] and one < xs[-1]]


@pytest.mark.parametrize("by_count", [False, True])
def test_bins_against_scikit_learn(by_count):
    requests, expected = [], []
    for rng, x, points in tables():
        count = int(rng.integers(2, 12))
        # A border that rounding moves to the other side of a number would change its bin, so the points are random.
        points = rng.normal(size=(40, 7)) * 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = KBinsDiscretizer(count, encode="onehot-dense" if count % 2 else "ordinal", strategy="quantile" if by_count else "uniform", subsample=None).fit(x)
        requests.append(bins(x, points, count, by_count, count % 2))
        expected.append((model, x, count, points))
    whole = 0
    for line, (model, x, count, points) in zip(run(requests), expected):
        borders, codes = split_bins(line, 7)
        same = True
        for j, (ours, theirs) in enumerate(zip(borders, model.bin_edges_)):
            if by_count:
                same_bits(ours, counted_borders(x[:, j], count))
            theirs = theirs[1:-1]
            alike = len(ours) == len(theirs) and np.allclose(ours, theirs, rtol=1e-12, atol=1e-15)
            # If a share ends just at a number, scikit-learn takes the middle to the next one too. But it works with percents,
            # so a rounding error can make it miss that, and then it takes one of both.
            assert alike or (by_count and count not in (2, 4, 5, 10) and any(k * len(x) % count == 0 for k in range(1, count)))
            same = same and alike
        there = model.transform(points)
        assert not same or (codes.reshape(there.shape) == there).all()
        whole += same
    assert whole > 20


def test_bins_of_other_numbers():
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    for marks in (False, True):
        borders, codes = split_bins(run([bins(x, [[math.nan], [2.0], [-9.0], [math.inf], [3.0], []], 4, True, marks)])[0], 1)
        assert borders == [[1.5, 2.5, 3.5]]
        codes = codes.reshape(6, -1)
        # A NaN has no bin. An item that a row lacks counts as 0.
        there = [None, 1, 0, 3, 2, 0]
        for row, code in zip(codes, there):
            if marks:
                assert row.tolist() == [float(code == k) for k in range(4)]
            else:
                assert math.isnan(row[0]) if code is None else row[0] == code


def test_wild_and_empty_tables():
    """Nothing panics, and a hole stays a hole."""
    rng, requests = np.random.default_rng(8), []
    for _ in range(60):
        rows = rng.choice(SPECIAL, size=(int(rng.integers(0, 9)), 3)).tolist()
        points = [[math.nan, 1.0, -1.0], [], [math.inf, -math.inf, 1e308]]
        for make in (ranks, bins, powers):
            requests.append(make(rows, points, width=3))
        requests += [ranks(rows, points, 0, True, width=3), ranks(rows, points, 1, width=3), bins(rows, points, 0, width=3), bins(rows, points, 1, True, True, width=3)]
    for line in run(requests):
        assert not line.startswith("unknown")
    for make in (ranks, powers):
        line = run([make([[1.0], [2.0], [4.0]], [[math.nan]])])[0]
        assert math.isnan(floats(line)[-1])
