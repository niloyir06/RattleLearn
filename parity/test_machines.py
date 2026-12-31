"""Support vector machines with kernels, against scikit-learn and against the conditions of the best answer, worked out by NumPy."""

import math

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine, make_blobs, make_classification
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from harness import SPECIAL, close, counts, floats, matrix, of_word, run, to_word, vector

LINEAR = ("linear",)


def rbf(gamma):
    return "rbf", gamma


def poly(gamma, shift, degree):
    return "poly", gamma, shift, degree


def words_of(kernel):
    name, *settings = kernel
    if name == "linear":
        return "0"
    if name == "rbf":
        return f"1 {to_word(settings[0])}"
    return f"2 {to_word(settings[0])} {to_word(settings[1])} {settings[2]}"


def theirs_of(kernel):
    name, *settings = kernel
    if name == "linear":
        return dict(kernel="linear")
    if name == "rbf":
        return dict(kernel="rbf", gamma=settings[0])
    return dict(kernel="poly", gamma=settings[0], coef0=settings[1], degree=settings[2])


def values(kernel, a, b):
    name, *settings = kernel
    if name == "linear":
        return a @ b.T
    if name == "rbf":
        return np.exp(-settings[0] * np.maximum(0, np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)))
    return (settings[0] * (a @ b.T) + settings[1]) ** settings[2]


def request_classes(x, y, classes, points, kernel, c=1.0, rounds=10_000_000, tol=1e-6, megabytes=100, threads=1, weights=(), width=None):
    width = x.shape[1] if width is None else width
    return (f"vector-classes {classes} {words_of(kernel)} {to_word(c)} {rounds} {to_word(tol)} {megabytes} {threads} {width} {matrix(x)} "
            f"{counts(y)} {vector(weights)} {matrix(points)}")


def request_numbers(x, y, points, kernel, c=1.0, epsilon=0.1, rounds=10_000_000, tol=1e-6, megabytes=100, threads=1, weights=(), width=None):
    width = x.shape[1] if width is None else width
    return (f"vector-numbers {words_of(kernel)} {to_word(c)} {to_word(epsilon)} {rounds} {to_word(tol)} {megabytes} {threads} {width} "
            f"{matrix(x)} {vector(y)} {vector(weights)} {matrix(points)}")


class Machine:
    """What our program says of a machine with some functions."""

    def __init__(self, line, width, functions):
        assert line != "none"
        self.words = line.split()
        count = self.ints(1)[0]
        self.supports = self.floats(count, width)
        self.coefs = self.floats(functions, count)
        self.bases = self.floats(1, functions)[0]

    def take(self, count):
        some, self.words = self.words[:count], self.words[count:]
        assert len(some) == count
        return some

    def ints(self, count):
        return np.array([int(word) for word in self.take(count)], dtype=int)

    def floats(self, rows, columns):
        return np.array([of_word(word) for word in self.take(rows * columns)]).reshape(rows, columns)


def classes_of(line, width, classes, points):
    pairs = classes * (classes - 1) // 2
    machine = Machine(line, width, pairs)
    machine.guess = machine.ints(points)
    machine.decisions = machine.floats(points, pairs)
    machine.heights = machine.floats(points, classes)
    assert not machine.words
    return machine


def numbers_of(line, width, points):
    machine = Machine(line, width, 1)
    machine.guess = machine.floats(1, points)[0]
    assert not machine.words
    return machine


def pairs_of(classes):
    return [(a, b) for a in range(classes) for b in range(a + 1, classes)]


def betas_of(machine, x):
    """The coefficients of all rows, for each function. Rows that are the same must be told apart by their order."""
    betas = np.zeros((len(machine.bases), len(x)))
    start = 0
    for k, row in enumerate(machine.supports):
        while not np.array_equal(row, x[start]):
            start += 1
        betas[:, start] = machine.coefs[:, k]
        start += 1
    return betas


def is_best(gram, beta, base, lows, highs, caps, tol):
    """The conditions that only the best answer meets. Each row is in its band with a coefficient of 0, or at its edge, or beyond it with
    the greatest coefficient."""
    f = gram @ beta + base
    size = np.abs(beta).sum()
    slack = tol + 1e-11 * (np.abs(gram) @ np.abs(beta)) + 1e-12
    assert abs(beta.sum()) <= 1e-6 * size
    assert np.all(np.abs(beta) <= caps)
    assert np.all((f >= lows - slack) | (beta == caps))
    assert np.all((f <= lows + slack) | (beta <= 0))
    assert np.all((f <= highs + slack) | (beta == -caps))
    assert np.all((f >= highs - slack) | (beta >= 0))


def loss(gram, beta, base, lows, highs, caps):
    f = gram @ beta + base
    outside = np.maximum(0, np.maximum(lows - f, f - highs))
    return 0.5 * beta @ gram @ beta + caps[caps > 0] @ outside[caps > 0]


def ends(y, a, b):
    """The band and the rows of a pair of classes."""
    of = (y == a) | (y == b)
    return of, np.where(y == b, 1.0, -np.inf), np.where(y == b, np.inf, -1.0)


def check_pairs(machine, x, y, classes, kernel, c, tol=1e-6, weights=1.0):
    gram, betas = values(kernel, x, x), betas_of(machine, x)
    for beta, base, (a, b) in zip(betas, machine.bases, pairs_of(classes)):
        of, lows, highs = ends(y, a, b)
        assert np.all(beta[~of] == 0)
        is_best(gram[np.ix_(of, of)], beta[of], base, lows[of], highs[of], (c * weights * np.ones(len(x)))[of], tol)


REAL = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


def real(name):
    x, y = REAL[name](return_X_y=True)
    return StandardScaler().fit_transform(x), y


# ---- Classes


@pytest.mark.parametrize("kernel", [LINEAR, rbf(0.02), rbf(0.3), poly(0.05, 1.0, 3), poly(0.1, 0.0, 2)], ids=str)
@pytest.mark.parametrize("c", [0.01, 1.0, 100.0])
def test_two_classes_against_scikit_learn(kernel, c):
    requests, problems = [], []
    for seed in range(5):
        x, y = make_classification(160, 6, n_informative=4, flip_y=0.1, random_state=seed)
        points = np.random.default_rng(seed).normal(size=(50, 6)) * 2
        requests.append(request_classes(x, y, 2, points, kernel, c=c))
        problems.append((x, y, points))
    for line, (x, y, points) in zip(run(requests), problems):
        machine = classes_of(line, 6, 2, len(points))
        check_pairs(machine, x, y, 2, kernel, c)
        theirs = SVC(C=c, tol=1e-7, **theirs_of(kernel)).fit(x, y)
        expected = theirs.decision_function(points)
        size = np.abs(expected).max()
        # LIBSVM keeps kernels as floats of 32 bits. With a great C that is worth more than its tolerance, so ours is nearer to the best.
        near = 1e-3 if c == 100.0 else 1e-4
        close(machine.decisions[:, 0], expected, rtol=near, atol=near * size)
        gram, their_beta, caps = values(kernel, x, x), np.zeros(len(x)), np.full(len(x), c)
        their_beta[theirs.support_] = theirs.dual_coef_[0]
        band = ends(y, 0, 1)[1:]
        beta = betas_of(machine, x)[0]
        spare = 2e-6 * np.abs(beta).sum()  # So much can a loss be over the best one if all rows are in place up to 1e-6.
        assert loss(gram, beta, machine.bases[0], *band, caps) <= loss(gram, their_beta, theirs.intercept_[0], *band, caps) + spare
        sure = np.abs(expected) > 1e-3 * size
        assert np.array_equal(machine.guess[sure], theirs.predict(points)[sure])
        close(machine.decisions[:, 0], values(kernel, points, machine.supports) @ machine.coefs[0] + machine.bases[0], rtol=1e-9, atol=1e-9 * size)


@pytest.mark.parametrize("name", REAL)
def test_real_data_against_scikit_learn(name):
    x, y = real(name)
    classes = int(y.max()) + 1
    kernel = rbf(1 / x.shape[1])
    machine = classes_of(run([request_classes(x, y, classes, x, kernel, threads=4, tol=1e-5)])[0], x.shape[1], classes, len(x))
    check_pairs(machine, x, y, classes, kernel, 1.0, tol=1e-5)
    theirs = SVC(tol=1e-6, decision_function_shape="ovo", **theirs_of(kernel)).fit(x, y)
    expected = theirs.decision_function(x).reshape(len(x), -1)
    if classes > 2:
        expected = -expected  # Ours are over 0 for the later class, always. Theirs are for the earlier one if there are more than 2.
    close(machine.decisions, expected, rtol=1e-3, atol=1e-3)
    assert np.mean(machine.guess == theirs.predict(x)) > 0.999
    assert len(machine.supports) == pytest.approx(len(theirs.support_), abs=2)
    theirs.decision_function_shape = "ovr"
    if classes > 2:
        close(machine.heights, theirs.decision_function(x), rtol=2e-3, atol=2e-3)
        chances = machine.heights - machine.heights.min(axis=1, keepdims=True)
        chances = chances / chances.sum(axis=1, keepdims=True)
        assert roc_auc_score(y, chances, multi_class="ovr") > 0.99
    else:
        assert roc_auc_score(y, machine.decisions[:, 0]) == pytest.approx(roc_auc_score(y, theirs.decision_function(x)), abs=1e-4)


def hard():
    """Problems that need hundreds of thousands of steps of LIBSVM."""
    x, y = real("cancer")
    yield x, y, 1000.0
    rng = np.random.default_rng(0)
    for size in (300, 1000):
        x = rng.normal(size=(size, 20))
        score = x @ rng.normal(size=20)
        yield x, (score + rng.normal(size=size) * np.std(score) * 0.3 > 0).astype(int), 100.0


def test_hard_problems_need_few_steps():
    problems = list(hard())
    # There are up to 5 searches of so many steps each. Without jumps they aren't enough for any of these.
    requests = [request_classes(x, y, 2, x, LINEAR, c=c, tol=1e-3, rounds=50_000) for x, y, c in problems]
    for line, (x, y, c) in zip(run(requests), problems):
        machine = classes_of(line, x.shape[1], 2, len(x))
        check_pairs(machine, x, y, 2, LINEAR, c, tol=1e-3)
        # At its usual tolerance LIBSVM's decisions are off by up to 0.2 here. They come to ours as the tolerance shrinks.
        theirs = SVC(C=c, kernel="linear", tol=1e-4).fit(x, y)
        gram, caps, beta = x @ x.T, np.full(len(x), c), betas_of(machine, x)[0]
        their_beta = np.zeros(len(x))
        their_beta[theirs.support_] = theirs.dual_coef_[0]
        band = ends(y, 0, 1)[1:]
        assert loss(gram, beta, machine.bases[0], *band, caps) <= loss(gram, their_beta, theirs.intercept_[0], *band, caps) * (1 + 1e-6)
        expected = theirs.decision_function(x)
        close(machine.decisions[:, 0], expected, rtol=1e-3, atol=0.02)
        assert np.mean(machine.guess == theirs.predict(x)) >= 0.99


@pytest.mark.parametrize("rounds", [99, 100, 101, 200])
def test_the_number_of_steps(rounds):
    x, y = real("wine")
    y = (y == 0).astype(int)
    line = run([request_classes(x, y, 2, x, LINEAR, c=1000.0, tol=1e-6, rounds=rounds)])[0]
    if line != "none":
        check_pairs(classes_of(line, x.shape[1], 2, len(x)), x, y, 2, LINEAR, 1000.0, tol=1e-6)
    assert rounds == 99 or line != "none"  # A jump comes after 100 steps.


def test_votes():
    """The votes are as in LIBSVM: a pair counts for the first class if its function is under 0 here, and else for the second one."""
    x, y = make_blobs(240, 5, centers=6, cluster_std=6.0, random_state=1)
    points = np.random.default_rng(3).normal(size=(500, 5)) * 8
    machine = classes_of(run([request_classes(x, y, 6, points, rbf(0.02))])[0], 5, 6, len(points))
    votes = np.zeros((len(points), 6))
    leaning = np.zeros((len(points), 6))
    for p, (a, b) in enumerate(pairs_of(6)):
        first = machine.decisions[:, p] < 0
        votes[first, a] += 1
        votes[~first, b] += 1
        leaning[:, a] -= machine.decisions[:, p]
        leaning[:, b] += machine.decisions[:, p]
    assert np.array_equal(machine.guess, votes.argmax(axis=1))
    close(machine.heights, votes + leaning / (3 * (np.abs(leaning) + 1)), rtol=1e-12)
    assert len(np.unique(votes.max(axis=1))) > 1
    assert np.mean(machine.guess == SVC(gamma=0.02, tol=1e-7).fit(x, y).predict(points)) > 0.995


@pytest.mark.parametrize("part", range(4))
def test_random_problems(part):
    rng = np.random.default_rng(part)
    requests, problems = [], []
    for index in range(40):
        rows, width, classes = int(rng.integers(2, 90)), int(rng.integers(1, 6)), int(rng.integers(2, 5))
        x = rng.normal(size=(rows, width))
        if index % 3 == 0:
            x = np.round(x)  # Rows that are the same, some of them of other classes.
        y = rng.integers(0, classes, size=rows)
        kernel = [LINEAR, rbf(10.0 ** rng.integers(-3, 3)), poly(0.5, 1.0, int(rng.integers(0, 4)))][index % 3]
        c = 10.0 ** rng.integers(-2, 3)
        weights = np.ones(rows) if index % 2 else rng.integers(0, 4, size=rows) * rng.random()
        if weights.sum() == 0:
            weights[0] = 1
        requests.append(request_classes(x, y, classes, x, kernel, c=c, tol=1e-5, weights=() if index % 2 else weights))
        problems.append((x, y, classes, kernel, c, weights))
    for line, (x, y, classes, kernel, c, weights) in zip(run(requests), problems):
        machine = classes_of(line, x.shape[1], classes, len(x))
        if len(np.unique(x, axis=0)) == len(x):
            check_pairs(machine, x, y, classes, kernel, c, tol=1e-5, weights=weights)
        gram = values(kernel, x, machine.supports)
        close(machine.decisions, gram @ machine.coefs.T + machine.bases, rtol=1e-7, atol=1e-7)


def test_threads_and_room_change_nothing():
    x, y = real("digits")
    x, y = x[:600], y[:600]
    lines = run([request_classes(x, y, 10, x[:50], rbf(1 / 64), threads=threads, megabytes=megabytes, tol=1e-3)
                 for threads, megabytes in ((0, 100), (1, 0), (1, 1), (2, 100), (3, 1), (8, 100), (60, 0))])
    assert len(set(lines)) == 1


def test_weights():
    """A weight of 2 is the same as two copies, one of 0 as no row, and all weights count as a factor of C."""
    rng = np.random.default_rng(5)
    x, y = make_classification(100, 5, flip_y=0.1, random_state=3)
    weights = rng.integers(0, 4, size=100)
    copies = np.repeat(np.arange(100), weights)
    kernel = rbf(0.2)
    a, b, d = [classes_of(line, 5, 2, 100) for line in run([
        request_classes(x, y, 2, x, kernel, weights=weights), request_classes(x[copies], y[copies], 2, x, kernel),
        request_classes(x, y, 2, x, kernel, weights=weights * 4.0, c=0.25)])]
    close(a.decisions, b.decisions, rtol=1e-4, atol=1e-4)
    close(a.decisions, d.decisions, rtol=1e-4, atol=1e-4)
    theirs = SVC(gamma=0.2, tol=1e-7).fit(x, y, sample_weight=weights)
    close(a.decisions[:, 0], theirs.decision_function(x), rtol=1e-4, atol=1e-4)
    for bad in ([-1.0] + [1.0] * 99, [math.nan] + [1.0] * 99, [0.0] * 100, [1.0] * 99, [math.inf] * 100):
        assert run([request_classes(x, y, 2, x, kernel, weights=bad)]) == ["none"]


# ---- Odd input


def test_absent_classes():
    x = np.random.default_rng(0).normal(size=(30, 3))
    some = np.array([0, 2] * 15)
    zeros, ones, three = run([request_classes(x, np.zeros(30), 2, x, rbf(1.0)), request_classes(x, np.ones(30), 2, x, rbf(1.0)),
                              request_classes(x, some, 4, x, rbf(1.0))])
    for line, sign in ((zeros, -1), (ones, 1)):
        machine = classes_of(line, 3, 2, 30)
        assert len(machine.supports) == 0
        assert np.all(machine.decisions == sign)
        assert np.all(machine.guess == (sign + 1) // 2)
    machine = classes_of(three, 3, 4, 30)
    assert set(machine.guess) <= {0, 2}
    theirs = SVC(gamma=1.0, tol=1e-7).fit(x, some)
    close(machine.decisions[:, 1], theirs.decision_function(x), rtol=1e-4, atol=1e-4)


def test_shapes():
    x, y = make_classification(40, 4, random_state=1)
    ragged = [list(row[:3]) if i % 5 == 0 else list(row) for i, row in enumerate(x)]
    filled = np.array([list(row) + [0.0] * (4 - len(row)) for row in ragged])
    long = [list(row) + [9.0] for row in x]
    a, b, wide, plain, cut, empty, short = run([
        request_classes(ragged, y, 2, ragged, rbf(0.5), width=4), request_classes(filled, y, 2, filled, rbf(0.5)),
        request_classes(x, y, 2, x, rbf(0.5), width=6), request_classes(x, y, 2, x, rbf(0.5)),
        request_classes(long, y, 2, long, rbf(0.5), width=4), request_classes(np.zeros((0, 4)), [], 2, x, rbf(0.5)),
        request_classes(x, y[:30], 2, x, rbf(0.5))])
    assert a == b
    assert plain == cut
    close(classes_of(wide, 6, 2, 40).decisions, classes_of(plain, 4, 2, 40).decisions)
    classes_of(empty, 4, 2, 40)
    classes_of(short, 4, 2, 40)
    assert run([request_classes(x, y, 2, x, rbf(0.5), rounds=0)]) == ["none"]


def test_the_rows_are_all_the_same():
    x, y = np.ones((20, 2)), np.array([0, 1] * 10)
    for kernel in (LINEAR, rbf(1.0), poly(1.0, 0.0, 2)):
        machine = classes_of(run([request_classes(x, y, 2, x, kernel)])[0], 2, 2, 20)
        assert len(set(machine.guess)) == 1
        assert np.all(np.abs(machine.decisions) <= 1 + 1e-6)


def test_numbers_that_are_none():
    x, y = make_classification(30, 3, n_informative=2, n_redundant=0, random_state=7)
    requests = []
    for value in (math.nan, math.inf, -math.inf):
        broken = x.copy()
        broken[4, 1] = value
        requests.append(request_classes(broken, y, 2, x, LINEAR))
        requests.append(request_numbers(broken, x[:, 0], x, LINEAR))
        targets = x[:, 0].copy()
        targets[3] = value
        requests.append(request_numbers(x, targets, x, rbf(1.0)))
        requests.append(request_classes(x, y, 2, x, rbf(1.0), tol=math.nan))
    for c in (math.nan, -1.0, -math.inf):
        requests.append(request_classes(x, y, 2, x, rbf(1.0), c=c))
    requests.append(request_numbers(x, x[:, 0], x, rbf(1.0), epsilon=math.nan))
    assert set(run(requests)) == {"none"}


def test_an_infinite_c():
    """No row may be in the margin. That has an answer if the classes can be told apart."""
    x, y = make_blobs(60, 3, centers=2, cluster_std=1.0, random_state=3)
    a, b = run([request_classes(x, y, 2, x, LINEAR, c=math.inf), request_classes(x, y, 2, x, LINEAR, c=1e6)])
    close(classes_of(a, 3, 2, 60).decisions, classes_of(b, 3, 2, 60).decisions, rtol=1e-5)


def test_wild_items_never_give_a_bad_fit():
    rng = np.random.default_rng(9)
    requests, problems = [], []
    for index in range(200):
        rows, width = int(rng.integers(1, 12)), int(rng.integers(1, 4))
        x = np.where(rng.random((rows, width)) < 0.1, rng.choice(SPECIAL, size=(rows, width)), rng.normal(size=(rows, width)))
        y = rng.integers(0, 2, size=rows)
        kernel = [LINEAR, rbf(0.5), poly(0.5, 1.0, 2)][index % 3]
        requests.append(request_classes(x, y, 2, x[:1], kernel, tol=1e-4, rounds=10000))
        problems.append((x, y, kernel))
    good = 0
    with np.errstate(all="ignore"):
        for line, (x, y, kernel) in zip(run(requests), problems):
            if line == "none":
                continue
            good += 1
            machine = classes_of(line, x.shape[1], 2, 1)
            assert np.all(np.isfinite(machine.coefs)) and np.all(np.isfinite(machine.bases))
            if np.all(np.isfinite(x)) and np.abs(x).max() < 1e6:
                check_pairs(machine, x, y, 2, kernel, 1.0, tol=1e-4)
    assert good > 60


def test_gamma():
    """The same as `gamma="scale"`."""
    rng = np.random.default_rng(2)
    tables = [rng.normal(size=(50, 4)) * 3 + 100, rng.normal(size=(1, 7)), rng.random((300, 1))]
    lines = run([f"vector-gamma {x.shape[1]} {matrix(x)}" for x in tables] + [f"vector-gamma 3 {matrix(np.ones((5, 3)))}", f"vector-gamma 3 {matrix([])}"])
    for line, x in zip(lines, tables):
        close(floats(line), [SVC(gamma="scale").fit(x, np.arange(len(x)) % 2)._gamma if len(x) > 1 else 1 / (x.shape[1] * x.var())], rtol=1e-12)
    assert [floats(line)[0] for line in lines[3:]] == [1, 1]


# ---- Numbers


@pytest.mark.parametrize("kernel", [LINEAR, rbf(0.1), poly(0.1, 1.0, 2)], ids=str)
@pytest.mark.parametrize("epsilon", [0.0, 1.0, 30.0])
def test_diabetes_against_scikit_learn(kernel, epsilon):
    x, y = load_diabetes(return_X_y=True)
    x = StandardScaler().fit_transform(x)
    rows = np.unique(x, axis=0, return_index=True)[1]
    x, y = x[np.sort(rows)], y[np.sort(rows)]
    settings = (0.1, 10.0)
    gram = values(kernel, x, x)
    lines = run([request_numbers(x, y, x, kernel, c=c, epsilon=epsilon, tol=1e-4) for c in settings])
    for line, c in zip(lines, settings):
        machine = numbers_of(line, x.shape[1], len(x))
        beta = betas_of(machine, x)[0]
        is_best(gram, beta, machine.bases[0], y - epsilon, y + epsilon, np.full(len(x), c), 1e-4)
        close(machine.guess, gram @ beta + machine.bases[0], rtol=1e-9)
        theirs = SVR(C=c, epsilon=epsilon, tol=1e-5, **theirs_of(kernel)).fit(x, y)
        their_beta = np.zeros(len(x))
        their_beta[theirs.support_] = theirs.dual_coef_[0]
        caps = np.full(len(x), c)
        close(loss(gram, beta, machine.bases[0], y - epsilon, y + epsilon, caps),
              loss(gram, their_beta, theirs.intercept_[0], y - epsilon, y + epsilon, caps), rtol=1e-6)
        close(machine.guess, theirs.predict(x), rtol=1e-3, atol=2e-2)


def test_numbers_with_weights():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(120, 3))
    y = np.sin(2 * x[:, 0]) + x[:, 1] + 0.1 * rng.normal(size=120) + 7
    weights = rng.integers(0, 3, size=120) * 1.0
    machine = numbers_of(run([request_numbers(x, y, x, rbf(0.5), c=2.0, weights=weights)])[0], 3, 120)
    is_best(values(rbf(0.5), x, x), betas_of(machine, x)[0], machine.bases[0], y - 0.1, y + 0.1, 2.0 * weights, 1e-6)
    theirs = SVR(C=2.0, epsilon=0.1, gamma=0.5, tol=1e-7).fit(x, y, sample_weight=weights)
    close(machine.guess, theirs.predict(x), rtol=1e-5)


def test_a_band_around_everything():
    """No row is needed, and each base that leaves all rows in the band is as good. Ours is the middle, as in LIBSVM."""
    x = np.random.default_rng(1).normal(size=(20, 2))
    y = 5 + 0.01 * x[:, 0]
    machine = numbers_of(run([request_numbers(x, y, x, rbf(1.0), epsilon=1.0)])[0], 2, 20)
    assert len(machine.supports) == 0
    close(machine.guess, np.full(20, (y.min() + y.max()) / 2), rtol=1e-12)
    close(machine.guess, SVR(gamma=1.0, epsilon=1.0).fit(x, y).predict(x), rtol=1e-12)


@pytest.mark.parametrize("part", range(3))
def test_random_numbers(part):
    rng = np.random.default_rng(20 + part)
    requests, problems = [], []
    for index in range(40):
        rows, width = int(rng.integers(1, 100)), int(rng.integers(1, 6))
        size = 10.0 ** rng.integers(-3, 4)
        x = rng.normal(size=(rows, width))
        y = size * (rng.normal(size=rows) + rng.normal() * 3)
        kernel = [LINEAR, rbf(10.0 ** rng.integers(-2, 2)), poly(0.5, 1.0, 2)][index % 3]
        c, epsilon = size * 10.0 ** rng.integers(-2, 2), size * rng.choice([0, 0.1, 1])
        weights = np.ones(rows) if index % 2 else rng.integers(1, 4, size=rows) * rng.random()
        requests.append(request_numbers(x, y, x, kernel, c=c, epsilon=epsilon, tol=1e-6 * size, weights=() if index % 2 else weights))
        problems.append((x, y, kernel, c, epsilon, weights, size))
    for line, (x, y, kernel, c, epsilon, weights, size) in zip(run(requests), problems):
        machine = numbers_of(line, x.shape[1], len(x))
        gram, beta = values(kernel, x, x), betas_of(machine, x)[0]
        is_best(gram, beta, machine.bases[0], y - epsilon, y + epsilon, c * weights, 1e-6 * size)
        theirs = SVR(C=c, epsilon=epsilon, tol=1e-7 * size, **theirs_of(kernel)).fit(x, y, sample_weight=weights)
        close(machine.guess, theirs.predict(x), rtol=1e-3, atol=1e-3 * size)
