"""The way back from changed rows, against scikit-learn's `inverse_transform` and against the rows themselves."""

import numpy as np
import pytest
from scipy import special
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, QuantileTransformer, StandardScaler

from harness import SPECIAL, close, floats, matrix, ragged, run, same_bits, to_word, vector, wild

DATA = [load_iris, load_wine, load_breast_cancer, load_diabetes]


def undo(kind, rows, points, others, count=0, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return f"undo {kind} {count} {threads} {width} {matrix(rows)} {matrix(points)} {matrix(others)}"


def parts(line, points, others, between=None):
    """The changed rows, the rows made of them, and those made of the others."""
    all_of = np.array(floats(line))
    size, width = len(points) * (between or points.shape[1]), points.shape[1]
    there, rest = all_of[:size], all_of[size:]
    assert len(rest) == (len(points) + len(others)) * width
    return there.reshape(len(points), -1), rest[: points.size].reshape(-1, width), rest[points.size:].reshape(-1, width)


@pytest.mark.parametrize("load", DATA)
@pytest.mark.parametrize("kind", ["standard", "range"])
def test_scales(load, kind):
    x = load().data
    other = np.random.default_rng(0).normal(size=(50, x.shape[1])) * 3
    way = (StandardScaler() if kind == "standard" else MinMaxScaler((-1, 3))).fit(x)
    there, back, others = parts(run([undo(kind, x, x[:70], other)])[0], x[:70], other)
    close(there, way.transform(x[:70]), rtol=1e-10, atol=1e-10)
    close(back, x[:70], rtol=1e-12, atol=1e-12 * np.abs(x).max())
    close(others, way.inverse_transform(other), rtol=1e-10, atol=1e-10 * np.abs(x).max())


def test_normal_chances():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(-6, 6, 5000), rng.normal(size=5000), 10.0 ** rng.uniform(-300, 0, 200), [0.0, 0.67448975, -0.67448975]])
    close(floats(run([f"normal-chances {vector(x)}"])[0]), special.ndtr(x), rtol=2e-14, atol=0)
    ends = floats(run([f"normal-chances {vector([7.0, -7.0, np.inf, -np.inf, 1e300, np.nan])}"])[0])
    low, high = special.ndtr(-6.0), special.ndtr(6.0)
    close(ends[:5], [high, low, high, low, high], rtol=1e-13, atol=0)
    assert np.isnan(ends[5])


@pytest.mark.parametrize("load", DATA)
@pytest.mark.parametrize("normal", [False, True])
@pytest.mark.parametrize("count", [10, 100, 1000])
def test_ranks(load, normal, count):
    x = load().data
    count = min(count, len(x))
    rng = np.random.default_rng(count)
    other = rng.normal(size=(200, x.shape[1])) if normal else rng.random((200, x.shape[1]))
    way = QuantileTransformer(n_quantiles=count, output_distribution="normal" if normal else "uniform", subsample=None).fit(x)
    kind = "normal-ranks" if normal else "ranks"
    _, back, others = parts(run([undo(kind, x, x, other, count)])[0], x, other)
    close(others, way.inverse_transform(other), rtol=1e-9, atol=1e-11 * np.abs(x).max())
    close(back, way.inverse_transform(way.transform(x)), rtol=1e-6 if normal else 1e-9, atol=1e-6 * np.abs(x).max() if normal else 1e-11 * np.abs(x).max())
    if count == len(x):  # Every value is a knot, so each comes back.
        close(back, x, rtol=1e-9, atol=1e-9 * np.abs(x).max())


def test_the_ends_of_ranks():
    x = np.random.default_rng(3).normal(size=(500, 2))
    other = np.array([[0.0, 1.0], [1.0, 0.0], [-2.0, 3.0], [np.nan, 0.5]])
    low, high = x.min(0), x.max(0)
    _, _, others = parts(run([undo("ranks", x, x[:1], other, 50)])[0], x[:1], other)
    same_bits(others[:3].ravel(), [low[0], high[1], high[0], low[1], low[0], high[1]])
    assert np.isnan(others[3, 0]) and np.isfinite(others[3, 1])
    ends = np.vstack([low, high])
    there, back, others = parts(run([undo("normal-ranks", x, ends, np.array([[-9.0, 9.0]]), 50)])[0], ends, other[:1])
    assert there.min() < -5 and there.max() > 5
    same_bits(back.ravel(), ends.ravel())
    same_bits(others.ravel(), [low[0], high[1]])


@pytest.mark.parametrize("load", DATA)
@pytest.mark.parametrize("scales", [False, True])
def test_powers(load, scales):
    x = load().data
    there, back, _ = parts(run([undo("scaled-powers" if scales else "powers", x, x, x[:1])])[0], x, x[:1])
    # A high power near a pole keeps little of a number, so this asks for as much as the change can keep.
    way = PowerTransformer(standardize=scales).fit(x)
    away = np.abs(back - x) / np.abs(x).max(0)
    assert np.median(away) < 1e-14 and away.max() < 1e-7
    small = there[:20] * 0.5
    _, _, others = parts(run([undo("scaled-powers" if scales else "powers", x, x[:1], small)])[0], x[:1], small)
    close(others, way.inverse_transform(small), rtol=1e-5, atol=1e-5 * np.abs(x).max())


def test_one_power():
    """The same powers as scikit-learn, so only the way back is compared."""
    rng = np.random.default_rng(5)
    way = PowerTransformer(standardize=False).fit(rng.normal(size=(5, 1)))
    for power in [-3.0, -1.0, -0.5, 0.0, 1e-9, 0.3, 1.0, 1.5, 2.0, 2.5, 4.0]:
        x = np.concatenate([rng.normal(size=300) * 2, 10.0 ** rng.uniform(-12, 1, 100), -(10.0 ** rng.uniform(-12, 1, 100)), [0.0]])
        way.lambdas_ = np.array([power])
        y = way.transform(x[:, None])[:, 0]
        ours = np.array(floats(run([f"unreshaped {to_word(power)} {vector(y)}"])[0]))
        slope = np.where(x < 0, (1 + np.abs(x)) ** (1 - power), (1 + np.abs(x)) ** (power - 1))
        allowed = 1e-14 * np.abs(x) + 2e-15 * np.abs(y) / slope
        # scikit-learn makes `y` by `log1p` and `expm1` as well, so near 0 it is right too.
        assert (np.abs(ours - x) <= allowed * 20).all(), power


def test_what_no_number_is_changed_to():
    # With a power of -1 the largest numbers become almost 1. With 3 the least ones become almost -1.
    found = floats(run([f"unreshaped {to_word(-1.0)} {vector([1.0, 1.5, 0.5])}", ])[0])
    assert np.isinf(found[0]) and np.isnan(found[1])
    close(found[2:], [1.0], rtol=1e-14)
    found = floats(run([f"unreshaped {to_word(3.0)} {vector([-1.0, -1.5, -0.5])}"])[0])
    assert found[0] == -np.inf and np.isnan(found[1])
    close(found[2:], [-1.0], rtol=1e-14)


@pytest.mark.parametrize("load", DATA)
@pytest.mark.parametrize("count", [1, 3])
def test_principal(load, count):
    x = load().data
    _, back, _ = parts(run([undo("principal", x, x, np.zeros((0, x.shape[1])), count)])[0], x, x[:0], count)
    way = PCA(count, svd_solver="full").fit(x)
    close(back, way.inverse_transform(way.transform(x)), rtol=1e-7, atol=1e-8 * np.abs(x).max())


@pytest.mark.parametrize("load", [load_iris, load_wine])
def test_chains(load):
    x = load().data
    width = x.shape[1]
    _, back, _ = parts(run([undo("chain", x, x, x[:0], width)])[0], x, x[:0], width)
    close(back, x, rtol=1e-8, atol=1e-8 * np.abs(x).max())
    _, back, _ = parts(run([undo("chain", x, x, x[:0], 2)])[0], x, x[:0], 2)
    way = make_pipeline(PowerTransformer(standardize=False), StandardScaler(), PCA(2, svd_solver="full")).fit(x)
    close(back, way.inverse_transform(way.transform(x)), rtol=1e-4, atol=1e-4 * np.abs(x).max())


@pytest.mark.parametrize("kind", ["standard", "range", "ranks", "normal-ranks", "powers", "scaled-powers", "principal", "chain"])
def test_any_numbers_and_threads(kind):
    """Nothing stops it, and the number of threads makes no difference."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        rows, others = wild(rng, 30, 3), ragged(rng, wild(rng, 40, 3), 3)
        lines = run([undo(kind, rows, rows, others, 5, threads, width=3) for threads in (1, 4)])
        assert lines[0] == lines[1]
    x = np.random.default_rng(1).normal(size=(3000, 3))
    lines = run([undo(kind, x, x, x, 3, threads) for threads in (1, 2, 5)])
    assert len(set(lines)) == 1
