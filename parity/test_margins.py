"""Linear support vector machines with squared losses, against scikit-learn and against the slope worked out by NumPy.

scikit-learn's intercept has a penalty and ours has none. So the answers are compared where that changes nothing: with mirrored
data, whose best intercept is 0, and with a great `intercept_scaling`, which leaves next to none of the penalty.
"""

import math

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine, make_classification
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, LinearSVR

from harness import SPECIAL, close, counts, floats, matrix, of_word, run, to_word, vector


def request_lines(x, y, classes, points, c=1.0, rounds=100, tol=1e-9, threads=1, weights=(), width=None):
    width = x.shape[1] if width is None else width
    return (f"vector-lines {classes} {to_word(c)} {rounds} {to_word(tol)} {threads} {width} {matrix(x)} {counts(y)} "
            f"{vector(weights)} {matrix(points)}")


def request_tube(x, y, points, c=1.0, epsilon=0.1, rounds=100, tol=1e-9, weights=(), width=None):
    width = x.shape[1] if width is None else width
    return (f"vector-tube {to_word(c)} {to_word(epsilon)} {rounds} {to_word(tol)} {width} {matrix(x)} {vector(y)} "
            f"{vector(weights)} {matrix(points)}")


def lines_of(line, width, points):
    """The weights and the intercept of each line, the classes of the points, and the heights there."""
    assert line != "none"
    words = line.split()
    count = int(words[0])
    numbers = np.array([of_word(word) for word in words[1:1 + count * (width + 1)]]).reshape(count, width + 1)
    rest = words[1 + count * (width + 1):]
    heights = np.array([of_word(word) for word in rest[points:]]).reshape(points, count)
    return numbers[:, :-1], numbers[:, -1], np.array([int(word) for word in rest[:points]]), heights


def tube_of(line, width):
    assert line != "none"
    numbers = floats(line)
    return numbers[:width], numbers[width], numbers[width + 1:]


def class_loss(x, signs, c, w, b, weights=1.0):
    """What the fit minimizes."""
    return 0.5 * w @ w + np.sum(c * weights * np.maximum(0, 1 - signs * (x @ w + b)) ** 2)


def class_slope(x, signs, c, w, b, weights=1.0):
    left = 2 * c * weights * signs * np.maximum(0, 1 - signs * (x @ w + b))
    grain = 1e-7 * np.sum(2 * c * weights * np.ones(len(x))) * np.append(np.abs(x).max(axis=0), 1)  # times 1e-8 below is rounding
    return np.append(x.T @ left - w, left.sum()), np.append(np.abs(x).T @ np.abs(left) + np.abs(w), np.abs(left).sum()) + grain


def number_loss(x, y, c, epsilon, w, b, weights=1.0):
    return 0.5 * w @ w + np.sum(c * weights * np.maximum(0, np.abs(y - x @ w - b) - epsilon) ** 2)


def number_slope(x, y, c, epsilon, w, b, weights=1.0):
    gap = y - x @ w - b
    left = 2 * c * weights * np.sign(gap) * np.maximum(0, np.abs(gap) - epsilon)
    return np.append(x.T @ left - w, left.sum()), np.append(np.abs(x).T @ np.abs(left) + np.abs(w), np.abs(left).sum())


def is_flat(slope, terms, tol=1e-8):
    assert np.all(np.abs(slope) <= tol * terms + 1e-12), np.max(np.abs(slope) / (terms + 1e-300))


REAL = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


def real(name):
    x, y = REAL[name](return_X_y=True)
    return StandardScaler().fit_transform(x), y


# ---- Two classes


@pytest.mark.parametrize("c", [1e-4, 0.01, 1.0, 100.0, 1e4])
def test_mirrored_rows_against_scikit_learn(c):
    """Of rows and their mirror images with the other class, the best line goes through 0. So the penalty of the intercept doesn't matter."""
    requests, expected = [], []
    for seed in range(6):
        half, y = make_classification(80, 6, n_informative=4, flip_y=0.1, random_state=seed)
        x, labels = np.vstack([half, -half]), np.append(y, 1 - y)
        requests.append(request_lines(x, labels, 2, x, c=c))
        expected.append((x, LinearSVC(C=c, dual=False, tol=1e-12, max_iter=100000, fit_intercept=False).fit(x, labels)))
    for line, (x, theirs) in zip(run(requests), expected):
        w, b, classes, heights = lines_of(line, x.shape[1], len(x))
        close(w[0], theirs.coef_[0], rtol=1e-6, atol=1e-8)
        close(b, 0.0, atol=1e-8)
        close(heights[:, 0], theirs.decision_function(x), rtol=1e-5, atol=1e-7)
        assert np.array_equal(classes, theirs.predict(x))


@pytest.mark.parametrize("part", range(3))
def test_the_slope_is_0_and_no_loss_is_lower(part):
    rng = np.random.default_rng(part)
    requests, problems = [], []
    for index in range(40):
        rows, width = int(rng.integers(2, 120)), int(rng.integers(1, 12))
        x = rng.normal(size=(rows, width)) * 10.0 ** rng.integers(-2, 3, size=width) + rng.normal(size=width)
        y = (x @ (rng.normal(size=width) / np.abs(x).max(axis=0)) + rng.normal(size=rows) * 0.3 > 0).astype(int)
        c = 10.0 ** rng.integers(-3, 4)
        weights = np.ones(rows) if index % 2 else rng.integers(0, 4, size=rows) * rng.random()
        if weights.sum() == 0:
            weights[0] = 1
        requests.append(request_lines(x, y, 2, x, c=c, weights=() if index % 2 else weights))
        problems.append((x, y, c, weights))
    for line, (x, y, c, weights) in zip(run(requests), problems):
        w, b, _, heights = lines_of(line, x.shape[1], len(x))
        signs = 2 * y - 1
        close(heights[:, 0], x @ w[0] + b[0], rtol=1e-9, atol=1e-9)
        is_flat(*class_slope(x, signs, c, w[0], b[0], weights), tol=1e-7)
        if 0 < y.sum() < len(y):
            theirs = LinearSVC(C=c, dual=False, tol=1e-10, max_iter=100000, intercept_scaling=100).fit(x, y, sample_weight=weights)
            best = class_loss(x, signs, c, w[0], b[0], weights)
            assert best <= class_loss(x, signs, c, theirs.coef_[0], theirs.intercept_[0], weights) * (1 + 1e-12)


@pytest.mark.parametrize("c", [0.001, 0.1, 10.0])
@pytest.mark.parametrize("name", REAL)
def test_real_data_against_scikit_learn(name, c):
    x, y = real(name)
    classes = int(y.max()) + 1
    w, b, guess, heights = lines_of(run([request_lines(x, y, classes, x, c=c, threads=4)])[0], x.shape[1], len(x))
    assert len(w) == (1 if classes == 2 else classes)
    theirs = LinearSVC(C=c, dual=False, tol=1e-11, max_iter=100000, intercept_scaling=1000).fit(x, y)
    for k in range(len(w)):
        signs = np.where(y == (1 if classes == 2 else k), 1, -1)
        is_flat(*class_slope(x, signs, c, w[k], b[k]))
        close(class_loss(x, signs, c, w[k], b[k]), class_loss(x, signs, c, theirs.coef_[k], theirs.intercept_[k]), rtol=1e-5)
    assert np.mean(guess == theirs.predict(x)) > 0.999
    close(heights, x @ w.T + b, rtol=1e-8, atol=1e-8)


def test_the_number_of_threads_changes_nothing():
    x, y = real("digits")
    assert len(set(run([request_lines(x, y, 10, x[:50], threads=threads, tol=1e-6) for threads in (0, 1, 2, 3, 8, 20)]))) == 1


def test_weights():
    """A weight of 2 is the same as two copies, one of 0 as no row, and all weights count as a factor of C."""
    rng = np.random.default_rng(5)
    x, y = make_classification(100, 5, flip_y=0.1, random_state=3)
    weights = rng.integers(0, 4, size=100)
    copies = np.repeat(np.arange(100), weights)
    a, b, d = run([request_lines(x, y, 2, x, weights=weights), request_lines(x[copies], y[copies], 2, x),
                   request_lines(x, y, 2, x, weights=weights * 4.0, c=0.25)])
    first = lines_of(a, 5, 100)
    for other in (lines_of(b, 5, 100), lines_of(d, 5, 100)):
        close(first[0], other[0], rtol=1e-8)
        close(first[1], other[1], rtol=1e-8)
    for bad in ([-1.0] + [1.0] * 99, [math.nan] + [1.0] * 99, [0.0] * 100, [1.0] * 99, [math.inf] * 100):
        assert run([request_lines(x, y, 2, x, weights=bad)]) == ["none"]


def test_a_shift_changes_only_the_intercept():
    x, y = make_classification(150, 4, flip_y=0.1, random_state=2)
    shift = np.array([100.0, -30.0, 0.0, 1000.0])
    a, b = run([request_lines(x, y, 2, x), request_lines(x + shift, y, 2, x + shift, tol=1e-8)])
    a, b = lines_of(a, 4, 150), lines_of(b, 4, 150)
    close(a[0], b[0], rtol=1e-6)
    close(a[3], b[3], rtol=1e-6, atol=1e-6)


# ---- Odd input


def test_absent_classes():
    x = np.random.default_rng(0).normal(size=(30, 3))
    some = np.array([0, 2] * 15)
    zeros, ones, three = run([request_lines(x, np.zeros(30), 2, x), request_lines(x, np.ones(30), 2, x), request_lines(x, some, 4, x)])
    w, b, guess, _ = lines_of(zeros, 3, 30)
    close(w, np.zeros((1, 3)))
    close(b, -1)
    assert np.all(guess == 0)
    w, b, guess, _ = lines_of(ones, 3, 30)
    close(w, np.zeros((1, 3)))
    close(b, 1)
    assert np.all(guess == 1)
    w, b, guess, _ = lines_of(three, 3, 30)
    assert set(guess) <= {0, 2}
    close(b[[1, 3]], [-1, -1])


def test_shapes():
    x, y = make_classification(40, 4, random_state=1)
    ragged = [list(row[:3]) if i % 5 == 0 else list(row) for i, row in enumerate(x)]
    filled = np.array([list(row) + [0.0] * (4 - len(row)) for row in ragged])
    a, b, wide, empty = run([request_lines(ragged, y, 2, ragged, width=4), request_lines(filled, y, 2, filled),
                             request_lines(x, y, 2, x, width=6), request_lines(np.zeros((0, 4)), [], 2, x)])
    assert a == b
    w, _, _, _ = lines_of(wide, 6, 40)
    assert np.all(w[0, 4:] == 0)
    lines_of(empty, 4, 40)
    assert run([request_lines(x, y, 2, x, rounds=0)]) == ["none"]


def test_constant_and_dependent_columns():
    x, y = make_classification(80, 4, flip_y=0.1, random_state=4)
    more = np.column_stack([x, np.zeros(80), np.full(80, 7.0), x[:, 0], x[:, 1] + x[:, 2]])
    w, b, _, _ = lines_of(run([request_lines(more, y, 2, more)])[0], 8, 80)
    is_flat(*class_slope(more, 2 * y - 1, 1.0, w[0], b[0]))
    assert w[0, 4] == 0
    close(w[0, 0], w[0, 6], rtol=1e-6)


@pytest.mark.parametrize("scale", [1e-200, 1e-100, 1e-9, 1e9, 1e100, 1e150, 1e300])
def test_wild_scales(scale):
    x, y = make_classification(60, 3, n_informative=2, n_redundant=0, flip_y=0.1, random_state=6)
    line = run([request_lines(x * scale, y, 2, x * scale, tol=1e-8)])[0]
    if scale <= 1e100:
        w, b, _, _ = lines_of(line, 3, 60)
        is_flat(*class_slope(x * scale, 2 * y - 1, 1.0, w[0], b[0]), tol=1e-7)
    else:
        assert line == "none" or np.all(np.isfinite(lines_of(line, 3, 60)[0]))


def test_numbers_that_are_none():
    x, y = make_classification(30, 3, n_informative=2, n_redundant=0, random_state=7)
    requests = []
    for value in (math.nan, math.inf, -math.inf):
        broken = x.copy()
        broken[4, 1] = value
        requests.append(request_lines(broken, y, 2, x))
        requests.append(request_tube(broken, x[:, 0], x))
        targets = x[:, 0].copy()
        targets[3] = value
        requests.append(request_tube(x, targets, x))
        requests.append(request_lines(x, y, 2, x, c=value))
        requests.append(request_lines(x, y, 2, x, tol=math.nan))
    requests.append(request_tube(np.zeros((0, 3)), [], x))
    assert set(run(requests)) == {"none"}


def test_wild_items_never_give_a_bad_fit():
    rng = np.random.default_rng(9)
    requests, problems = [], []
    for _ in range(150):
        rows, width = int(rng.integers(1, 12)), int(rng.integers(1, 4))
        x = np.where(rng.random((rows, width)) < 0.15, rng.choice(SPECIAL, size=(rows, width)), rng.normal(size=(rows, width)))
        y = rng.integers(0, 2, size=rows)
        requests.append(request_lines(x, y, 2, x[:1], tol=1e-7))
        problems.append((x, y))
    good = 0
    with np.errstate(all="ignore"):
        for line, (x, y) in zip(run(requests), problems):
            if line == "none":
                continue
            good += 1
            w, b, _, _ = lines_of(line, x.shape[1], 1)
            assert np.all(np.isfinite(x)) and np.all(np.isfinite(w)) and np.all(np.isfinite(b))
            is_flat(*class_slope(x, 2 * y - 1, 1.0, w[0], b[0]), tol=1e-6)
    assert good > 40


# ---- Numbers


@pytest.mark.parametrize("epsilon", [0.0, 0.1, 1.0, 30.0])
def test_diabetes_against_scikit_learn(epsilon):
    x, y = load_diabetes(return_X_y=True)
    x = StandardScaler().fit_transform(x)
    lines = run([request_tube(x, y, x, c=c, epsilon=epsilon) for c in (0.001, 0.1, 10.0)])
    for line, c in zip(lines, (0.001, 0.1, 10.0)):
        w, b, guess = tube_of(line, x.shape[1])
        is_flat(*number_slope(x, y, c, epsilon, w, b))
        close(guess, x @ w + b, rtol=1e-9)
        theirs = LinearSVR(C=c, epsilon=epsilon, loss="squared_epsilon_insensitive", dual=False, tol=1e-12, max_iter=100000,
                           intercept_scaling=1000).fit(x, y)
        close(number_loss(x, y, c, epsilon, w, b), number_loss(x, y, c, epsilon, theirs.coef_, theirs.intercept_), rtol=1e-4)
        assert number_loss(x, y, c, epsilon, w, b) <= number_loss(x, y, c, epsilon, theirs.coef_, theirs.intercept_) * (1 + 1e-12)
        close(w, theirs.coef_, rtol=1e-2, atol=1e-2)


def test_without_a_band_it_is_ridge():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(80, 5)) + 3
    y = x @ rng.normal(size=5) + rng.normal(size=80) + 50
    weights = rng.random(80)
    a, b = run([request_tube(x, y, x, c=2.0, epsilon=0.0), request_tube(x, y, x, c=2.0, epsilon=0.0, weights=weights)])
    for line, by in ((a, None), (b, weights)):
        w, base, _ = tube_of(line, 5)
        theirs = Ridge(alpha=0.25, solver="cholesky").fit(x, y, sample_weight=by)
        close(w, theirs.coef_, rtol=1e-8)
        close(base, theirs.intercept_, rtol=1e-8)


def test_a_band_around_everything():
    x = np.random.default_rng(1).normal(size=(20, 2))
    w, b, guess = tube_of(run([request_tube(x, 5 + 0.01 * x[:, 0], x, epsilon=1.0)])[0], 2)
    assert np.all(w == 0)
    close(b, np.mean(5 + 0.01 * x[:, 0]))


@pytest.mark.parametrize("part", range(3))
def test_random_numbers(part):
    rng = np.random.default_rng(20 + part)
    requests, problems = [], []
    for index in range(40):
        rows, width = int(rng.integers(1, 100)), int(rng.integers(1, 10))
        size = 10.0 ** rng.integers(-6, 7)
        x = rng.normal(size=(rows, width)) * 10.0 ** rng.integers(-2, 3, size=width)
        y = size * (rng.normal(size=rows) + rng.normal() * 3)
        c, epsilon = 10.0 ** rng.integers(-3, 4), size * rng.choice([0, 0.1, 1])
        weights = np.ones(rows) if index % 2 else rng.integers(1, 4, size=rows) * rng.random()
        requests.append(request_tube(x, y, x, c=c, epsilon=epsilon, weights=() if index % 2 else weights))
        problems.append((x, y, c, epsilon, weights))
    for line, (x, y, c, epsilon, weights) in zip(run(requests), problems):
        w, b, _ = tube_of(line, x.shape[1])
        slope, terms = number_slope(x, y, c, epsilon, w, b, weights)
        assert np.all(np.abs(slope) <= 1e-6 * terms + 1e-12 * np.abs(y).max() * c)
