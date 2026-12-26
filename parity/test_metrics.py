"""The scores, against scikit-learn's."""

import warnings

import numpy as np
from sklearn import metrics

from harness import close, counts, floats, matrix, of_word, run, vector


def test_classification():
    rng = np.random.default_rng(11)
    cases = []
    for _ in range(300):
        classes, size = int(rng.integers(1, 7)), int(rng.integers(1, 80))
        truth = rng.integers(0, classes, size=size)
        guess = np.where(rng.random(size) < rng.random(), truth, rng.integers(0, classes, size=size))
        cases.append((classes, truth, guess))
    lines = run([f"classification {k} {counts(t)} {counts(g)}" for k, t, g in cases])
    for (classes, truth, guess), line in zip(cases, lines):
        words = line.split()
        labels = list(range(classes))
        assert of_word(words[0]) == metrics.accuracy_score(truth, guess)
        ours = np.array([of_word(word) for word in words[1:1 + 3 * classes]]).reshape(classes, 3)
        theirs = metrics.precision_recall_fscore_support(truth, guess, labels=labels, zero_division=0)
        np.testing.assert_array_equal(ours[:, 0], theirs[0])
        np.testing.assert_array_equal(ours[:, 1], theirs[1])
        close(ours[:, 2], theirs[2], rtol=1e-15)
        cells = np.array([int(word) for word in words[1 + 3 * classes:]]).reshape(classes, classes)
        np.testing.assert_array_equal(cells, metrics.confusion_matrix(truth, guess, labels=labels))


def test_regression():
    rng = np.random.default_rng(12)
    cases = []
    for index in range(300):
        size = int(rng.integers(2, 100))
        truth = np.full(size, rng.normal()) if index % 10 == 0 else rng.normal(size=size) * 10.0 ** rng.integers(-3, 4)
        guess = truth.copy() if index % 7 == 0 else truth + rng.normal(size=size)
        if index % 10 == 0:
            truth, guess = np.round(truth), guess - truth + np.round(truth)
        cases.append((truth, guess))
    for (truth, guess), line in zip(cases, run([f"regression {vector(t)} {vector(g)}" for t, g in cases])):
        theirs = [metrics.mean_squared_error(truth, guess), metrics.mean_absolute_error(truth, guess), metrics.r2_score(truth, guess)]
        close(floats(line), theirs, rtol=1e-10, atol=1e-10)


def test_lengths_that_differ_survive():
    lines = run(["classification 2 3 0 1 1 1 0", "classification 2 0 0", f"regression {vector([1, 2])} {vector([])}"])
    assert of_word(lines[0].split()[0]) == 1 / 3
    assert np.isnan(of_word(lines[1].split()[0]))


def test_roc_auc():
    rng = np.random.default_rng(13)
    cases = []
    for index in range(300):
        size = int(rng.integers(2, 200))
        truth = rng.integers(0, 2, size=size)
        truth[:2] = [0, 1]
        scores = rng.normal(size=size) + truth * rng.random() * 3
        if index % 3 == 0:
            scores = np.round(scores)  # many draws, and zeros of either sign
        cases.append((truth, scores))
    for (truth, scores), line in zip(cases, run([f"auc {counts(t)} {vector(s)}" for t, s in cases])):
        close(of_word(line), metrics.roc_auc_score(truth, scores), rtol=1e-12)
        ups, downs = scores[truth == 1], scores[truth == 0]
        pairs = (ups[:, None] > downs).sum() + 0.5 * (ups[:, None] == downs).sum()
        assert of_word(line) == pairs * 2 / (2.0 * (len(ups) * len(downs)))


def test_roc_auc_without_pairs():
    for truth in ([], [1, 1], [0, 0, 5]):
        assert np.isnan(of_word(run([f"auc {counts(truth)} {vector([0.5] * len(truth))}"])[0]))


def test_log_loss():
    rng = np.random.default_rng(14)
    cases = []
    for index in range(200):
        classes, size = int(rng.integers(2, 6)), int(rng.integers(2, 60))
        truth = rng.integers(0, classes, size=size)
        chances = rng.dirichlet(np.full(classes, 0.3), size=size)
        if index % 4 == 0:
            chances = np.eye(classes)[rng.integers(0, classes, size=size)]
        cases.append((classes, truth, chances))
    for (classes, truth, chances), line in zip(cases, run([f"log_loss {counts(t)} {matrix(c)}" for _, t, c in cases])):
        close(of_word(line), metrics.log_loss(truth, chances, labels=range(classes)), rtol=1e-9)


def test_means_over_classes():
    rng = np.random.default_rng(15)
    cases = []
    for _ in range(300):
        classes, size = int(rng.integers(1, 7)), int(rng.integers(1, 80))
        truth = rng.integers(0, classes, size=size)
        cases.append((classes, truth, np.where(rng.random(size) < 0.6, truth, rng.integers(0, classes, size=size))))
    for (classes, truth, guess), line in zip(cases, run([f"class_means {k} {counts(t)} {counts(g)}" for k, t, g in cases])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = [metrics.balanced_accuracy_score(truth, guess), metrics.f1_score(truth, guess, labels=range(classes), average="macro", zero_division=0)]
        close(floats(line), theirs, rtol=1e-12)


def test_a_constant_truth():
    """The mean of equal numbers may be another one by a rounding. The score has to be 1 or 0 even so."""
    lines = run([f"regression {vector([0.1] * n)} {vector(guess)}" for n in range(1, 40) for guess in ([0.1] * n, [0.2] * n)])
    assert [floats(line)[2] for line in lines] == [1.0, 0.0] * 39
