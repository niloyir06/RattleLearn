"""Rates of classes, agreement beyond chance, and errors of numbers, against scikit-learn's."""

import math
import warnings

import numpy as np
import pytest
from sklearn import metrics
from sklearn.datasets import load_diabetes, load_iris
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import GaussianNB

from harness import SPECIAL, close, counts, floats, of_word, run, to_word, vector


def labels(seed, count=250):
    """True classes and answers. Now and then a class is absent from one of them or from both."""
    rng = np.random.default_rng(seed)
    for index in range(count):
        classes, size = int(rng.integers(1, 9)), int(rng.integers(1, 90))
        truth, other = rng.integers(0, classes, size=size), rng.integers(0, classes, size=size)
        if index % 5 == 0:
            truth = np.full(size, rng.integers(0, classes))
        if index % 7 == 0:
            other = np.full(size, rng.integers(0, classes))
        yield classes, truth, np.where(rng.random(size) < rng.random(), truth, other)


BETAS = [1.0, 0.5, 2.0, 0.0, 17.0, math.inf]


@pytest.mark.parametrize("average", ["macro", "weighted", "micro", "only"])
@pytest.mark.parametrize("rate", ["precision", "recall", "fbeta", "jaccard"])
def test_rates(rate, average):
    rng = np.random.default_rng(1)
    cases = [(BETAS[i % 6], int(rng.integers(0, k)), k, t, g) for i, (k, t, g) in enumerate(labels(hash((rate, average)) % 1000))]
    name = lambda beta, one: f"{rate}{' ' + to_word(beta) if rate == 'fbeta' else ''} {average}{f' {one}' if average == 'only' else ''}"
    lines = run([f"rate_score {name(beta, one)} {k} {counts(t)} {counts(g)}" for beta, one, k, t, g in cases])
    for (beta, one, classes, truth, guess), line in zip(cases, lines):
        ours = floats(line)
        assert to_word(ours[0]) == to_word(ours[1])
        how = {"labels": list(range(classes)), "average": None if average == "only" else average, "zero_division": 0}
        score = {"precision": metrics.precision_score, "recall": metrics.recall_score, "jaccard": metrics.jaccard_score,
                 "fbeta": lambda *a, **b: metrics.fbeta_score(*a, beta=beta, **b)}[rate]
        theirs = score(truth, guess, **how)
        close(ours[0], theirs[one] if average == "only" else theirs, rtol=1e-13)


def test_agreement():
    cases = list(labels(3, 400))
    for (classes, truth, guess), line in zip(cases, run([f"agreement_scores {k} {counts(t)} {counts(g)}" for k, t, g in cases])):
        words = line.split()
        matthews, kappas = of_word(words[0]), floats(" ".join(words[1:4]))
        assert [int(word) for word in words[4:]] == list(np.bincount(truth, minlength=classes))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            close(matthews, metrics.matthews_corrcoef(truth, guess), rtol=1e-12)
            how = {"labels": list(range(classes))}
            theirs = [metrics.cohen_kappa_score(truth, guess, weights=weights, **how) for weights in (None, "linear", "quadratic")]
        close(kappas, theirs, rtol=1e-11, atol=1e-11)


def test_labels_past_the_classes():
    """A class that isn't among the first ones counts nowhere, as if scikit-learn gets only some `labels`."""
    truth, guess = [0, 1, 7, 1, 0], [0, 7, 7, 1, 1]
    line = run([f"rate_score recall macro 2 {counts(truth)} {counts(guess)}"])[0]
    close(floats(line)[0], metrics.recall_score(truth, guess, labels=[0, 1], average="macro"))


def test_nothing_and_different_lengths():
    empty = vector([])
    lines = run([f"rate_score recall {average} 0 0 0" for average in ("macro", "weighted", "micro", "only 3")]
                + ["agreement_scores 0 0 0", "agreement_scores 3 3 0 1 2 1 0", f"number_scores {to_word(0.5)} {empty} {empty}",
                   f"number_scores {to_word(0.5)} {vector([1, 2, 4])} {vector([2])}"])
    assert math.isnan(floats(lines[0])[0]) and [floats(line)[0] for line in lines[1:4]] == [0, 0, 0]
    assert of_word(lines[4].split()[0]) == 0
    assert lines[5].split()[4:] == ["1", "1", "1"]
    assert all(math.isnan(x) for x in floats(lines[6])[:6])
    ours = floats(lines[7])
    assert (ours[0], ours[2], ours[4], ours[5]) == (1, 1, 1, 0.5)


def numbers(seed):
    rng = np.random.default_rng(seed)
    for index in range(300):
        size = int(rng.integers(2, 100))
        truth = np.abs(rng.normal(size=size)) * 10.0 ** rng.integers(-3, 4)
        guess = np.abs(truth + rng.normal(size=size))
        if index % 10 == 0:
            truth = np.round(truth)
        if index % 20 == 0:
            truth = np.full(size, truth[0])
        if index % 40 == 0:
            guess = truth + 3
        if index % 30 == 5:
            guess = truth.copy()
        yield float(rng.random()), truth, guess


def number_scores(truth, guess, share):
    return [
        metrics.median_absolute_error(truth, guess), metrics.root_mean_squared_error(truth, guess),
        metrics.mean_absolute_percentage_error(truth, guess), metrics.mean_squared_log_error(truth, guess),
        metrics.max_error(truth, guess), metrics.mean_pinball_loss(truth, guess, alpha=share), metrics.explained_variance_score(truth, guess),
    ]


def test_numbers():
    cases = list(numbers(4))
    lines = run([f"number_scores {to_word(share)} {vector(t)} {vector(g)}" for share, t, g in cases])
    for (share, truth, guess), line in zip(cases, lines):
        ours, theirs = floats(line), number_scores(truth, guess, share)
        close(ours[[0, 1, 2, 4, 5]], np.array(theirs)[[0, 1, 2, 4, 5]], rtol=1e-12)
        # The logarithm of 1 + x is as exact as 1 + x, while scikit-learn's is as exact as x.
        close(ours[3], theirs[3], rtol=1e-9, atol=1e-14)
        close(ours[6], theirs[6], rtol=1e-9, atol=1e-9)


def test_special_numbers():
    """What isn't a number shows up in every error, and isn't passed over."""
    rng = np.random.default_rng(5)
    for _ in range(100):
        truth, guess = rng.choice(SPECIAL, size=7), rng.choice(SPECIAL, size=7)
        ours = floats(run([f"number_scores {to_word(0.3)} {vector(truth)} {vector(guess)}"])[0])
        with np.errstate(all="ignore"):
            gaps = np.abs(truth - guess)
            if np.isnan(gaps).any():
                assert np.isnan(ours[[0, 1, 2, 4, 5]]).all()
            else:
                assert ours[4] == gaps.max() or (np.isinf(gaps.sum()) and ours[4] == gaps.max())
                close(ours[0], np.median(gaps))


def test_real_data():
    x, y = load_iris(return_X_y=True)
    guess = cross_val_predict(GaussianNB(), x, y, cv=5)
    line = run([f"agreement_scores 3 {counts(y)} {counts(guess)}"])[0]
    close(of_word(line.split()[0]), metrics.matthews_corrcoef(y, guess))
    close(of_word(line.split()[1]), metrics.cohen_kappa_score(y, guess))
    x, y = load_diabetes(return_X_y=True)
    guess = cross_val_predict(Ridge(), x, y, cv=5)
    close(floats(run([f"number_scores {to_word(0.9)} {vector(y)} {vector(guess)}"])[0]), number_scores(y, guess, 0.9))
