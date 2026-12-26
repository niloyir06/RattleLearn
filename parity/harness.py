"""Sends requests to the Rattle program `cli`, and reads its answers without losing a bit."""

import ctypes
import ctypes.util
import math
import os
import struct
import subprocess
from pathlib import Path

import numpy as np

CLI = os.environ.get("RATTLELEARN_CLI", str(Path(__file__).parent.parent / "bazel-bin" / "cli" / "cli"))


def to_word(value):
    return struct.pack(">d", float(value)).hex()


def of_word(word):
    return struct.unpack(">d", bytes.fromhex(word.rjust(16, "0")))[0]


def vector(values):
    values = np.asarray(values, dtype=float).ravel()
    return " ".join([str(len(values)), *map(to_word, values)])


def matrix(rows):
    """The rows may differ in length, which the library has to survive."""
    return " ".join([str(len(rows)), *map(vector, rows)])


def counts(values):
    return " ".join([str(len(values)), *(str(int(value)) for value in values)])


def run(requests):
    """Answers a list of lines, in one run of the program."""
    done = subprocess.run([CLI], input="\n".join(requests) + "\n", capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    lines = done.stdout.splitlines()
    assert len(lines) == len(requests), (len(lines), len(requests))
    unknown = [line for line in lines if line.startswith("unknown")]
    assert not unknown, unknown[0]
    return lines


def floats(line):
    return np.array([of_word(word) for word in line.split()])


def same_bits(ours, expected):
    """Equal to the bit, but that any NaN equals any other."""
    ours, expected = np.atleast_1d(ours), np.atleast_1d(np.asarray(expected, dtype=float))
    assert ours.shape == expected.shape, (ours.shape, expected.shape)
    for mine, theirs in zip(ours, expected):
        both_nan = math.isnan(mine) and math.isnan(theirs)
        assert both_nan or to_word(mine) == to_word(theirs), (mine, theirs)


def close(ours, expected, rtol=1e-9, atol=1e-12):
    np.testing.assert_allclose(ours, expected, rtol=rtol, atol=atol)


SPECIAL = [0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324, 2.2250738585072014e-308, 1.7976931348623157e308,
           -1.7976931348623157e308, math.inf, -math.inf, math.nan, 1e-300, 1e300, 0.1, 1 / 3]


def vectors(seed, count=200, most=40):
    """Random vectors: ordinary ones, ones of wild sizes, and ones with infinities and NaNs."""
    rng = np.random.default_rng(seed)
    made = [np.array([]), np.array([0.0]), np.array([-0.0]), np.array([math.nan]), np.array([math.inf, -math.inf])]
    for index in range(count):
        size = int(rng.integers(0, most))
        if index % 4 < 2:
            made.append(rng.normal(size=size) * 10.0 ** rng.integers(-3, 4))
        elif index % 4 == 2:
            made.append(rng.normal(size=size) * 10.0 ** rng.integers(-160, 160, size=size))
        else:
            made.append(rng.choice(SPECIAL, size=size))
    return made


def plain_sum(values):
    total = 0.0
    for value in values:
        total += value
    return total


fma = ctypes.CDLL(ctypes.util.find_library("m")).fma
fma.restype, fma.argtypes = ctypes.c_double, [ctypes.c_double] * 3


def plain_chain(xs, ys):
    """The sum of the products from left to right. Each one is added to the sum with one rounding, not two."""
    total = 0.0
    for x, y in zip(xs, ys):
        total = fma(x, y, total)
    return total


def plain_dot(xs, ys):
    """The library's product of two rows: 8 sums of every eighth product, their sum, and then what is left."""
    xs, ys = ([float(x) for x in items[: min(len(xs), len(ys))]] for items in (xs, ys))
    whole = len(xs) // 8 * 8
    a, b, c, d, e, f, g, h = (plain_chain(xs[lane:whole:8], ys[lane:whole:8]) for lane in range(8))
    total = ((a + e) + (c + g)) + ((b + f) + (d + h))
    for x, y in zip(xs[whole:], ys[whole:]):
        total = fma(x, y, total)
    return total


def plain_distance(xs, ys):
    """The squared distance, up to the shorter one's end."""
    total = 0.0
    for x, y in zip(xs, ys):
        gap = float(x) - float(y)
        total = fma(gap, gap, total)
    return total


def plain_moments(values):
    """The mean and the variance of a list, one operation after the other, as the library's definitions have them."""
    with np.errstate(all="ignore"):
        size = np.float64(len(values))
        mean = np.float64(plain_sum(values)) / size
        return mean, plain_sum((np.float64(value) - mean) * (np.float64(value) - mean) for value in values) / size


def cells(rows, j):
    """A column of ragged rows. An item that a row lacks is 0."""
    return [np.float64(row[j]) if j < len(row) else np.float64(0.0) for row in rows]


def wild(rng, height, width):
    """A matrix of one of three kinds: ordinary, of wild sizes, and with infinities, NaNs and signed zeros."""
    kind = rng.integers(0, 3)
    if kind == 0:
        return rng.normal(size=(height, width))
    if kind == 1:
        return rng.normal(size=(height, width)) * 10.0 ** rng.integers(-150, 150, size=(height, width))
    return rng.choice(SPECIAL, size=(height, width))


def ragged(rng, rows, width):
    """Now and then a row is shorter or longer than `width`."""
    if rng.random() < 0.6:
        return [list(row) for row in rows]
    return [list(row[: rng.integers(0, width + 1)]) if rng.random() < 0.2 else list(row) + [7.0] * int(rng.integers(0, 2)) for row in rows]
