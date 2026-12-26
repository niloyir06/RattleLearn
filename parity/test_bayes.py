"""Gaussian naive Bayes, against scikit-learn's."""

import numpy as np
from sklearn import datasets
from sklearn.naive_bayes import GaussianNB

from harness import cells, close, counts, floats, matrix, of_word, plain_moments, ragged, run, same_bits, to_word


def request(x, labels, queries, classes, smoothing=1e-9):
    return f"bayes {x.shape[1]} {classes} {to_word(smoothing)} {matrix(x)} {counts(labels)} {matrix(queries)}"


def check(x, labels, queries, classes, line, smoothing=1e-9):
    theirs, width, words = GaussianNB(var_smoothing=smoothing).fit(x, labels), x.shape[1], line.split()
    of = lambda part: np.array([of_word(word) for word in part])
    close(of(words[:classes]), theirs.class_prior_, rtol=1e-15)
    fitted = of(words[classes : classes + 2 * classes * width]).reshape(2, classes, width)
    close(fitted[0], theirs.theta_, rtol=1e-11, atol=1e-13)
    close(fitted[1], theirs.var_, rtol=1e-11)
    rows = np.array(words[classes + 2 * classes * width :]).reshape(len(queries), 2 * classes + 1)
    close([of(row) for row in rows[:, :classes]], theirs.predict_joint_log_proba(queries), rtol=1e-9, atol=1e-9)
    close([of(row) for row in rows[:, classes:-1]], theirs.predict_proba(queries), rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(rows[:, -1].astype(int), theirs.predict(queries))


def test_bayes():
    rng = np.random.default_rng(50)
    cases = []
    for _ in range(80):
        classes, width, height = int(rng.integers(2, 5)), int(rng.integers(1, 6)), int(rng.integers(20, 90))
        labels = np.concatenate([np.repeat(np.arange(classes), 2), rng.integers(0, classes, height - 2 * classes)])
        x = rng.normal(size=(classes, width))[labels] * 2 + rng.normal(size=(height, width))
        cases.append((x, labels, rng.normal(size=(10, width)) * 2, classes))
    for case, line in zip(cases, run([request(*case) for case in cases])):
        check(*case, line)


def test_real_data():
    for load in (datasets.load_iris, datasets.load_wine, datasets.load_breast_cancer):
        x, labels = load(return_X_y=True)
        case = (x[::2], labels[::2], x[1::2], labels.max() + 1)
        check(*case, run([request(*case)])[0])


def test_smoothing_saves_a_constant_column():
    rng = np.random.default_rng(51)
    x = np.column_stack([rng.normal(size=40), np.full(40, 3.0)])
    labels = np.arange(40) % 2
    check(x, labels, x, 2, run([request(x, labels, x, 2, 1e-3)])[0], 1e-3)


def test_many_points_at_once():
    """The fast way takes the logarithms once. It has to agree with one point at a time, bit for bit."""
    rng = np.random.default_rng(52)
    pairs = []
    for case in range(40):
        classes, width = int(rng.integers(2, 5)), int(rng.integers(1, 6))
        labels = np.repeat(np.arange(classes), 8)
        x, queries = rng.normal(size=(len(labels), width)), rng.normal(size=(9, width))
        if case % 4 == 1:
            queries[rng.integers(9), rng.integers(width)] = rng.choice([np.nan, np.inf, -np.inf, 1e200])
        if case % 4 == 2:
            x[:, 0] = 1.0  # No variance, so without smoothing this divides by 0.
        rest = request(x, labels, queries, classes, 0.0 if case % 4 == 2 else 1e-9).split(" ", 1)[1]
        pairs += [f"bayes {rest}", f"bayes-each {rest}"]
    lines = run(pairs)
    for fast, slow in zip(lines[::2], lines[1::2]):
        assert fast == slow


def test_the_fit_is_its_definition_to_the_bit():
    """The fast way adds the rows of all classes in one pass. Each class has to come out as it does alone.

    Some rows are too short or too long, some have no label, and some labels are of no class.
    """
    rng = np.random.default_rng(53)
    cases = []
    for _ in range(120):
        height, width, classes = int(rng.integers(1, 60)), int(rng.integers(1, 12)), int(rng.integers(1, 5))
        rows = ragged(rng, rng.normal(size=(height, width)) * 10.0 ** rng.integers(-3, 4, size=width), width)
        cases.append((rows, rng.integers(0, classes + 1, max(0, height + int(rng.integers(-3, 4)))), width, classes))
    requests = [f"bayes {width} {classes} {to_word(1e-3)} {matrix(rows)} {counts(labels)} 0" for rows, labels, width, classes in cases]
    for (rows, labels, width, classes), line in zip(cases, run(requests)):
        extra = 1e-3 * max(plain_moments(cells(rows, j))[1] for j in range(width))
        means, variances = [], []
        for c in range(classes):
            for j in range(width):
                mean, variance = plain_moments([x for x, label in zip(cells(rows, j), labels) if label == c])
                means.append(mean)
                variances.append(variance + extra)
        same_bits(floats(line)[classes:], means + variances)
