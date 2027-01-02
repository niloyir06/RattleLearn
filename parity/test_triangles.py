"""Cholesky's decomposition, which the library makes in blocks, against the plain definition line by line. Every bit has to be the same."""

import math

import numpy as np
import pytest

from harness import SPECIAL, floats, matrix, plain_dot, run, same_bits, to_word


def item(row, i):
    return np.float64(row[i]) if i < len(row) else np.float64(0.0)


def front(lines, row):
    """What the lines have to be multiplied by to make the row, one number after the other."""
    out = []
    for above in lines:
        j = len(out)
        out.append(float((item(row, j) - plain_dot(out, above)) / item(above, j)))
    return out


def lower(square, ridge):
    done = []
    for row in square:
        some = front(done, row)
        rest = float(item(row, len(some)) + np.float64(ridge) - plain_dot(some, some))
        if not 0.0 < rest:
            return None
        done.append(some + [math.sqrt(rest)])
    return done


def made(rng, size, scale=None):
    """A positive definite matrix up to its diagonal."""
    parts = rng.normal(size=(size, size + 2))
    if scale is not None:
        parts *= 10.0 ** rng.integers(-scale, scale + 1, size=(size, 1))
    square = parts @ parts.T
    return [row[: i + 1] for i, row in enumerate(square)]


def check(line, rows):
    if rows is None:
        assert line == "none"
    else:
        same_bits(floats(line), np.concatenate([np.array(row, dtype=float) for row in rows]))


def decomposition(square, ridge=0.0, threads=1):
    return f"every-triangle {to_word(ridge)} {threads} {matrix(square)}"


# The library takes 4 rows at a time, by 3 lines, 8 items, 24 lines above, 96 rows and 256 items.
SMALL = [*range(1, 34), 39, 40, 41, 47, 48, 49, 50, 51, 52, 53, 55, 56, 57, 71, 72, 73, 75, 76, 95, 96, 97, 100, 101, 108]


def test_every_small_size():
    rng = np.random.default_rng(1)
    squares = [made(rng, size, [None, 3][size % 2]) for size in SMALL]
    for line, square in zip(run([decomposition(square, 0.1) for square in squares]), squares):
        check(line, lower(square, 0.1))


@pytest.mark.parametrize("size", [265, 293, 305])
def test_long_lines(size):
    square = made(np.random.default_rng(size), size)
    wanted = lower(square, 0.5)
    for line in run([decomposition(square, 0.5, threads) for threads in (1, 2, 3, 4, 7)]):
        check(line, wanted)


def test_threads_give_the_same():
    square = made(np.random.default_rng(2), 700)
    lines = run([decomposition(square, 0.5, threads) for threads in (1, 2, 4, 5)])
    assert lines[0] != "none" and len(set(lines)) == 1


def test_no_decomposition():
    """Somewhere in a block a pivot isn't above 0."""
    rng = np.random.default_rng(3)
    requests, wanted = [], []
    for size, bad in [(1, 0), (5, 4), (30, 2), (30, 26), (60, 47), (60, 48), (60, 51), (60, 59)]:
        for value in (0.0, -1.0, math.nan, -math.inf):
            square = made(rng, size)
            square[bad][bad] = value
            requests.append(decomposition(square))
            wanted.append(lower(square, 0.0))
    for line, rows in zip(run(requests), wanted):
        check(line, rows)
    assert all(rows is None for rows in wanted)


def test_fronts():
    """Any lines do, even if they are too short or hold no numbers, and any number of rows."""
    rng = np.random.default_rng(4)
    requests, wanted = [], []
    for round in range(120):
        above, count = int(rng.integers(0, 80)), int(rng.integers(0, 12)) if round % 4 else int(rng.integers(40, 60))
        lines = [rng.normal(size=i + 1 + int(rng.integers(0, 3)) * (round % 2)) for i in range(above)]
        for i, line in enumerate(lines):
            line[i] += 3.0
        rows = [rng.normal(size=above + int(rng.integers(0, 3)) * (round % 2)) for _ in range(count)]
        if round % 3 == 2:
            for some in (lines, rows):
                for row in some:
                    if rng.random() < 0.2:
                        row[rng.integers(0, len(row) + 1) :] = rng.choice(SPECIAL)
        if round % 5 == 4:
            lines, rows = ([row[: int(rng.integers(0, len(row) + 1))] if rng.random() < 0.3 else row for row in some] for some in (lines, rows))
        requests.append(f"every-front {matrix(lines)} {matrix(rows)}")
        with np.errstate(all="ignore"):
            wanted.append([front(lines, row) for row in rows])
    for line, rows in zip(run(requests), wanted):
        same_bits(floats(line), np.concatenate([np.array(row, dtype=float) for row in rows] + [np.array([])]))


def test_fronts_of_long_lines():
    rng = np.random.default_rng(5)
    lines = made(rng, 290)
    for i, line in enumerate(lines):
        line[i] = 20.0 + abs(line[i])
    rows = rng.normal(size=(9, 290))
    same_bits(floats(run([f"every-front {matrix(lines)} {matrix(rows)}"])[0]), np.concatenate([front(lines, row) for row in rows]))
