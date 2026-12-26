"""The linear models, against scikit-learn's."""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

from harness import close, counts, floats, matrix, run, to_word, vector


def problems(seed, count=80):
    rng = np.random.default_rng(seed)
    made = []
    for _ in range(count):
        width = int(rng.integers(1, 8))
        height = int(rng.integers(width + 3, 90))
        x = rng.normal(size=(height, width)) * 10.0 ** rng.integers(-3, 4, size=width) + rng.normal(size=width)
        y = (x / x.std(axis=0)) @ rng.normal(size=width) + rng.normal() * 5 + rng.normal(size=height) * 0.3
        made.append((x, y))
    return made


def ridge(x, y, alpha, tolerance=1e-10, threads=1):
    return f"ridge {threads} {x.shape[1]} {to_word(alpha)} {to_word(tolerance)} {matrix(x)} {vector(y)}"


def check_regression(x, y, line, theirs, rtol):
    assert line != "none"
    values, width = floats(line), x.shape[1]
    scales = x.std(axis=0)
    close(values[:width] * scales, theirs.coef_ * scales, rtol=rtol, atol=rtol * y.std())
    close(values[width], theirs.intercept_, rtol=rtol, atol=rtol * (np.abs(y).max() + np.abs(theirs.coef_ * x.mean(axis=0)).sum()))
    close(values[width + 1:], theirs.predict(x), rtol=rtol, atol=rtol * np.abs(y).max())


def test_linear_regression():
    cases = problems(20)
    for (x, y), line in zip(cases, run([ridge(x, y, 0.0) for x, y in cases])):
        check_regression(x, y, line, LinearRegression(tol=0).fit(x, y), 1e-9)


def test_better_than_the_default_where_scales_differ():
    """By default, scikit-learn 1.9 drops the directions that are 10^6 times smaller than the largest.

    So it misses the least squares if the columns' scales differ by that much. Ours has to match a solution that
    scales the columns first, and to leave no larger error than scikit-learn's.
    """
    differ = 0
    cases = problems(20)
    for (x, y), line in zip(cases, run([ridge(x, y, 0.0) for x, y in cases])):
        weights, theirs = floats(line)[: x.shape[1]], LinearRegression().fit(x, y).coef_
        centered, scales = x - x.mean(axis=0), x.std(axis=0)
        best = np.linalg.lstsq(centered / scales, y - y.mean(), rcond=None)[0]
        close(weights * scales, best, rtol=1e-11, atol=1e-11)
        ours, other = (((y - y.mean() - centered @ w) ** 2).sum() for w in (weights, theirs))
        assert ours <= other * (1 + 1e-12)
        differ += other > ours * 1.01
    assert differ > 0


@pytest.mark.parametrize("alpha", [1e-3, 1.0, 100.0])
def test_ridge(alpha):
    cases = problems(21)
    for (x, y), line in zip(cases, run([ridge(x, y, alpha) for x, y in cases])):
        check_regression(x, y, line, Ridge(alpha=alpha, solver="svd").fit(x, y), 1e-9)


def test_real_regression_data():
    x, y = datasets.load_diabetes(return_X_y=True)
    lines = run([ridge(x, y, 0.0), ridge(x, y, 1.0)])
    check_regression(x, y, lines[0], LinearRegression().fit(x, y), 1e-8)
    check_regression(x, y, lines[1], Ridge(alpha=1.0, solver="svd").fit(x, y), 1e-9)


def test_bad_least_squares_are_refused():
    """A column that repeats another has no single answer, and a NaN has none at all."""
    rng = np.random.default_rng(22)
    x, y = rng.normal(size=(30, 2)), rng.normal(size=30)
    with_nan = x.copy()
    with_nan[3, 1] = np.nan
    constant = np.column_stack([x, np.full(30, 4.0)])
    lines = run([ridge(constant, y, 0.0), ridge(with_nan, y, 1.0), ridge(x, np.append(y[1:], np.inf), 1.0)])
    assert lines == ["none"] * 3
    # With a penalty, the repeated column has one answer.
    twice = np.column_stack([x, x[:, 0]])
    check_regression(twice, y, run([ridge(twice, y, 1.0)])[0], Ridge(alpha=1.0, solver="svd").fit(twice, y), 1e-9)


def test_a_returned_fit_is_flat():
    """Computes the slope of nearly singular problems anew. Whatever comes back has to be right."""
    rng = np.random.default_rng(23)
    cases = []
    for power in np.linspace(-14, -1, 60):
        x = rng.normal(size=(40, 3))
        x[:, 2] = x[:, 0] + x[:, 1] + rng.normal(size=40) * 10.0 ** power
        cases.append((x, rng.normal(size=40)))
    returned = 0
    for (x, y), line in zip(cases, run([ridge(x, y, 0.0) for x, y in cases])):
        if line == "none":
            continue
        returned += 1
        values = floats(line)
        centered = x - x.mean(axis=0)
        slope = centered.T @ (y - y.mean() - centered @ values[:3])
        assert (np.abs(slope) <= 1e-8 * np.linalg.norm(centered, axis=0) * np.linalg.norm(y)).all()
    assert returned >= 20


def logistic(x, labels, c, rounds=30, tolerance=1e-8):
    return f"logistic {x.shape[1]} {to_word(c)} {rounds} {to_word(tolerance)} {matrix(x)} {counts(labels)}"


def check_logistic(x, labels, c, line, rtol=1e-5):
    theirs = LogisticRegression(C=c, tol=1e-12, max_iter=100000, solver="newton-cholesky").fit(x, labels)
    assert line != "none"
    values, width = floats(line), x.shape[1]
    close(values[:width], theirs.coef_[0], rtol=rtol, atol=1e-7)
    close(values[width], theirs.intercept_[0], rtol=rtol, atol=1e-6)
    close(values[width + 1:], theirs.predict_proba(x)[:, 1], rtol=rtol, atol=1e-7)


@pytest.mark.parametrize("c", [0.01, 1.0, 100.0])
def test_logistic_regression(c):
    rng = np.random.default_rng(24)
    cases = []
    while len(cases) < 40:
        width, height = int(rng.integers(1, 6)), int(rng.integers(10, 120))
        x = rng.normal(size=(height, width))
        labels = (x @ rng.normal(size=width) + rng.normal() + rng.logistic(size=height) > 0).astype(int)
        if 0 < labels.sum() < height:
            cases.append((x, labels))
    for (x, labels), line in zip(cases, run([logistic(x, labels, c) for x, labels in cases])):
        check_logistic(x, labels, c, line)


def test_real_classification_data():
    x, labels = datasets.load_breast_cancer(return_X_y=True)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    check_logistic(x, labels, 1.0, run([logistic(x, labels, 1.0)])[0])


def test_logistic_without_enough_rounds_is_refused():
    rng = np.random.default_rng(25)
    x = rng.normal(size=(50, 3))
    labels = (x[:, 0] > 0).astype(int)
    assert run([logistic(x, labels, 1.0, rounds=1)]) == ["none"]


def test_sizes_around_each_block():
    """The fast code takes 64 or 128 rows, 4 rows, and 8 or 4 columns at a time, so each size next to those has its own path."""
    rng = np.random.default_rng(26)
    squares, chances = [], []
    for width in [1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 16, 17, 21, 32, 33, 50]:
        for height in [63, 64, 65, 66, 67, 127, 128, 129, 131]:
            x = rng.normal(size=(height, width))
            score = x @ rng.normal(size=width)
            squares.append((x, score + rng.normal(size=height)))
            if height in (63, 64, 65, 129):
                chances.append((x, (score + rng.logistic(size=height) * 2 > 0).astype(int)))
    for (x, y), line in zip(squares, run([ridge(x, y, 1.0) for x, y in squares])):
        check_regression(x, y, line, Ridge(alpha=1.0, solver="svd").fit(x, y), 1e-10)
    for (x, labels), line in zip(chances, run([logistic(x, labels, 0.5) for x, labels in chances])):
        check_logistic(x, labels, 0.5, line)


def test_ragged_rows_are_filled_with_zeros():
    """A row's missing items count as 0, and those past the width as nothing.

    So filling them in changes nothing but the order in which a row's products are added up, and with it the rounding."""
    rng = np.random.default_rng(27)
    pairs = []
    for case in range(60):
        height, width = int(rng.integers(20, 150)), int(rng.integers(2, 14))
        x, sizes = rng.normal(size=(height, width)), rng.integers(1, width + 3, height)
        sizes[rng.random(height) < 0.7] = width
        rows = [list(row[:size]) + [9.0] * max(0, size - width) for row, size in zip(x, sizes)]
        filled = np.array([(row + [0.0] * width)[:width] for row in rows])
        y = x.sum(axis=1) + rng.normal(size=height)
        if case % 2:
            pairs += [(f"logistic {width} {to_word(0.5)} 30 {to_word(1e-8)} {matrix(table)} {counts(y > 0)}", width) for table in (rows, filled)]
        else:
            pairs += [(f"ridge 1 {width} {to_word(1.0)} {to_word(1e-8)} {matrix(table)} {vector(y)}", width) for table in (rows, filled)]
    lines = run([request for request, _ in pairs])
    for one, other, (_, width) in zip(lines[::2], lines[1::2], pairs[::2]):
        assert one != "none"
        # The weights and the intercept. The predictions for rows that are too long differ.
        close(floats(one)[: width + 1], floats(other)[: width + 1], rtol=1e-11, atol=1e-12)


def test_refinement_goes_on_for_hard_problems():
    """Squaring the columns loses half of the digits where they are nearly dependent. Another round brings them back."""
    rng = np.random.default_rng(28)
    cases = []
    for power in [-2, -3, -4]:
        for _ in range(10):
            x = rng.normal(size=(200, 4))
            x[:, 3] = x[:, 0] - x[:, 1] + rng.normal(size=200) * 10.0**power
            cases.append((x, x @ rng.normal(size=4) + rng.normal(size=200) * 0.1, 10.0**-power))
    for (x, y, condition), line in zip(cases, run([ridge(x, y, 0.0) for x, y, _ in cases])):
        assert line != "none"
        best = np.linalg.lstsq(x - x.mean(axis=0), y - y.mean(), rcond=None)[0]
        close(floats(line)[:4], best, rtol=1e-12 * condition, atol=1e-12 * condition)


def test_predictions_for_many_rows_at_once():
    """The fast way takes 4 rows at a time. It has to agree with one row at a time, bit for bit."""
    rng = np.random.default_rng(29)
    requests = []
    for height in range(3, 40):
        width = int(rng.integers(1, 3))
        x = rng.normal(size=(height, width))
        requests.append(ridge(x, x.sum(axis=1) + rng.normal(size=height), 1.0))
    fast, slow = run(requests), run([request.replace("ridge", "ridge-each", 1) for request in requests])
    assert fast == slow and "none" not in fast


class Logistic:
    """The library's two ways to a logistic fit in plain NumPy, up to rounding. The last weight is the intercept."""

    def __init__(self, x, y, c):
        self.rows, self.y, self.c = np.hstack([x, np.ones((len(x), 1))]), y, c
        self.penalties = np.append(np.ones(x.shape[1]), 0.0)

    def slope(self, weights):
        return self.rows.T @ (self.c * (self.y - self.chances(weights))) - self.penalties * weights

    def chances(self, weights):
        return 1 / (1 + np.exp(-(self.rows @ weights)))

    def bends(self, weights, rows=None, scale=1.0):
        rows, chance = self.rows if rows is None else rows, self.chances(weights) if rows is None else np.full(len(rows), 0.5)
        return (rows * (scale * self.c * chance * (1 - chance))[:, None]).T @ rows + np.diag(self.penalties)

    def newton(self, rounds):
        weights = np.zeros(self.rows.shape[1])
        for _ in range(rounds):
            weights = weights + np.linalg.solve(self.bends(weights), self.slope(weights))
        return weights

    def quick(self, rounds):
        """BFGS from about the inverse at 0, each time with two steps of Newton's method along the line."""
        size = self.rows.shape[1]
        stride = max(1, len(self.rows) // 32 // size)
        inverse = np.linalg.inv(self.bends(np.zeros(size), self.rows[::stride], stride))
        weights, slope = np.zeros(size), self.slope(np.zeros(size))
        for _ in range(rounds):
            step, far = inverse @ slope, 0.0
            for _ in range(2):
                far += (self.slope(weights + far * step) @ step) / (step @ self.bends(weights + far * step) @ step)
            moved, following = far * step, self.slope(weights + far * step)
            change, weights, slope = slope - following, weights + moved, following
            turned, part = inverse @ change, 1 / (moved @ change)
            inverse = inverse + (1 + change @ turned * part) * part * np.outer(moved, moved) - part * (np.outer(turned, moved) + np.outer(moved, turned))
        return weights

    def steepness(self, weights):
        return np.abs(self.slope(weights)).max()


def logistic_cases(seed):
    rng = np.random.default_rng(seed)
    for width in (1, 2, 5, 8, 9, 13, 33):
        for height in (150, 1500):
            x = rng.normal(size=(height, width))
            # The columns depend on each other, or the first inverse would be too good.
            x = x + 0.5 * x[:, :1]
            y = (x @ rng.normal(size=width) * 2 / width**0.5 + 0.5 + rng.logistic(size=height) > 0).astype(int)
            yield width, x, y, Logistic(x, y, 0.7)


def test_the_quick_way_goes_by_its_definition():
    """Stops the quick way after each round in turn, by a tolerance between two rounds' slopes."""
    requests, expected = [], []
    for width, x, y, plain in logistic_cases(30):
        fits = [plain.quick(rounds) for rounds in range(6)]
        steepness = [plain.steepness(weights) for weights in fits]
        for r in range(6):
            if steepness[r] < 0.5 * min(steepness[:r], default=np.inf) and steepness[r] > 1e-7:
                tolerance = (steepness[r] * min(steepness[:r], default=4 * steepness[r])) ** 0.5
                requests.append(logistic(x, y, 0.7, rounds=r, tolerance=tolerance))
                expected.append(fits[r])
    assert len(requests) >= 50
    for line, weights in zip(run(requests), expected):
        assert line != "none"
        close(floats(line)[: len(weights)], weights, rtol=1e-9, atol=1e-10)


def test_newtons_method_is_the_way_out():
    """Gives so few rounds that the quick way ends too soon and Newton's method doesn't."""
    requests, expected = [], []
    for width, x, y, plain in [case for seed in range(31, 36) for case in logistic_cases(seed)]:
        for rounds in range(1, 5):
            newton, quick = plain.newton(rounds), plain.quick(rounds)
            least = min(plain.steepness(plain.quick(r)) for r in range(rounds + 1))
            if plain.steepness(newton) < 0.2 * least and least > 1e-9:
                tolerance = max((plain.steepness(newton) * least) ** 0.5, 1e-10)
                requests.append(logistic(x, y, 0.7, rounds=rounds, tolerance=tolerance))
                expected.append(newton)
    assert len(requests) >= 20
    for line, weights in zip(run(requests), expected):
        assert line != "none"
        close(floats(line)[: len(weights)], weights, rtol=1e-10, atol=1e-11)


def test_hard_logistic_fits():
    """Classes that a line separates, and columns of very different sizes. Whatever comes back has to be flat."""
    rng = np.random.default_rng(32)
    requests, cases = [], []
    for case in range(60):
        width, height = int(rng.integers(2, 12)), int(rng.integers(40, 2000))
        x = rng.normal(size=(height, width))
        score = x @ rng.normal(size=width)
        if case % 3 == 0:
            y, c = (score > 0).astype(int), 10.0 ** rng.integers(-2, 3)
        else:
            y, c = (score + rng.logistic(size=height) > 0).astype(int), 1.0
        if case % 3 == 1:
            x = x * 10.0 ** rng.integers(-2, 3, size=width)
        if case % 3 == 2:
            x = x + 30
        cases.append((x, y, c))
        requests.append(logistic(x, y, c, rounds=100, tolerance=1e-6))
    answered = 0
    for (x, y, c), line in zip(cases, run(requests)):
        if line != "none":
            answered += 1
            plain, weights = Logistic(x, y, c), floats(line)[: x.shape[1] + 1]
            assert plain.steepness(weights) <= 1e-6 + 1e-9 * np.abs(x).max() * len(x)
    assert answered >= 55


@pytest.mark.parametrize("height, width", [(8000, 32), (6000, 48), (3000, 64), (2500, 100), (1500, 131)])
def test_threads_change_no_bit(height, width):
    """The threads share the lines of the second derivatives out. A thread needs 16 lines and 4,000,000 products."""
    rng = np.random.default_rng(33)
    x = rng.normal(size=(height, width))
    y = x @ rng.normal(size=width) + rng.normal(size=height)
    lines = run([ridge(x, y, 1.0, threads=threads) for threads in (0, 1, 2, 3, 4, 5, 8, 100)])
    assert len(set(lines)) == 1
    check_regression(x, y, lines[0], Ridge(alpha=1.0, solver="svd").fit(x, y), 1e-9)


def test_fewer_rows_than_columns():
    """Many weights fit such data exactly. The library may give any of them, or refuse, but never a worse fit."""
    rng = np.random.default_rng(31)
    answered = 0
    for height, width in ((3, 5), (5, 5), (6, 5), (15, 20), (20, 20), (60, 100)):
        for _ in range(5):
            x, y = rng.normal(size=(height, width)), rng.normal(size=height)
            line = run([ridge(x, y, 0.0)])[0]
            if line != "none":
                found = floats(line)
                np.testing.assert_allclose(x @ found[:width] + found[width], y, atol=1e-8)
                answered += 1
    assert answered
