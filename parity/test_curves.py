"""Curves, thresholds and scores of chances, against scikit-learn's and against their definitions."""

import math
import warnings

import numpy as np
import pytest
from sklearn import metrics
from sklearn.calibration import calibration_curve
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import GaussianNB

from harness import SPECIAL, close, counts, floats, matrix, of_word, run, same_bits, to_word, vector


def cases(seed, count=250, chances=False):
    """Labels and scores, often with ties, and now and then with only one class."""
    rng = np.random.default_rng(seed)
    for index in range(count):
        size = int(rng.integers(1, 150))
        truth = rng.integers(0, 2, size=size)
        if index % 11 == 0:
            truth[:] = index % 2
        scores = rng.normal(size=size) + truth * rng.random() * 3
        if chances:
            scores = 1 / (1 + np.exp(-scores))
        if index % 3 == 0:
            scores = np.round(scores, 0 if index % 2 and not chances else 1)  # draws, and zeros of either sign
        yield truth, scores


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.mark.parametrize("drops", [0, 1])
def test_roc_curve(drops):
    all_cases = list(cases(1))
    for (truth, scores), line in zip(all_cases, run([f"roc_curve {drops} {counts(t)} {vector(s)}" for t, s in all_cases])):
        ours = floats(line).reshape(-1, 3)
        false_rate, true_rate, thresholds = metrics.roc_curve(truth, scores, pos_label=1, drop_intermediate=bool(drops))
        np.testing.assert_array_equal(ours, np.column_stack([thresholds, false_rate, true_rate]))


def test_precision_recall_curve():
    all_cases = list(cases(2))
    lines = run([f"{name} {counts(t)} {vector(s)}" for t, s in all_cases for name in ("precision_recall_curve", "average_precision")])
    for (truth, scores), line, average in zip(all_cases, lines[::2], lines[1::2]):
        ours = floats(line).reshape(-1, 3)
        precision, recall, thresholds = metrics.precision_recall_curve(truth, scores, pos_label=1)
        np.testing.assert_array_equal(ours, np.column_stack([np.append(thresholds, math.inf), precision, recall]))
        close(of_word(average), metrics.average_precision_score(truth, scores), rtol=1e-12)


def plain_points(truth, scores):
    for threshold in np.unique(scores + 0.0):
        taken = scores >= threshold
        hits, ups = (taken & (truth == 1)).sum(), (truth == 1).sum()
        yield threshold, hits / taken.sum(), hits / ups if ups else 1.0, hits, taken.sum(), ups


def test_thresholds():
    rng = np.random.default_rng(3)
    all_cases = [(float(rng.choice([0.5, 1.0, 0.8, 0.0])), t, s) for t, s in cases(4)]
    for (wanted, truth, scores), line in zip(all_cases, run([f"thresholds {to_word(w)} {counts(t)} {vector(s)}" for w, t, s in all_cases])):
        best, precise, full, answers = line.split(" | ") if not line.endswith("| ") else [*line[:-2].split(" | "), ""]
        points = list(plain_points(truth, scores))
        square = wanted * wanted
        # As the library: the first of the greatest, computed from the counts.
        worth = [(1 + square) * hits / (square * ups + taken) if square * ups + taken else 0.0 for *_, hits, taken, ups in points]
        same_bits(floats(best), points[int(np.argmax(worth))][:3])
        first = next((point[:3] for point in points if point[1] >= wanted), None)
        assert precise == "none" if first is None else (same_bits(floats(precise), first) is None)
        last = next(point[:3] for point in reversed(points) if point[2] >= wanted)
        same_bits(floats(full), last)
        given = np.array([int(word) for word in answers.split()])
        np.testing.assert_array_equal(given, scores >= points[int(np.argmax(worth))][0])
        if square and truth.any():
            close(max(worth), metrics.fbeta_score(truth, given, beta=wanted))


@pytest.mark.parametrize("by_count", [0, 1])
def test_calibration_curve(by_count):
    rng = np.random.default_rng(5)
    all_cases = [(int(rng.integers(1, 14)), t, c) for t, c in cases(6, chances=True)]
    if by_count:  # With no more values than bins, each has a bin of its own here.
        all_cases = [(bins, t, c) for bins, t, c in all_cases if len(np.unique(c)) > bins]
    lines = run([f"calibration_curve {by_count} {bins} {counts(t)} {vector(c)}" for bins, t, c in all_cases])
    differ = 0
    for (bins, truth, chances), line in zip(all_cases, lines):
        ours = floats(line).reshape(-1, 3)
        if by_count:
            # A bound that is a sample's own chance has to be exact, which NumPy's isn't always.
            order = np.sort(chances)
            places = [(len(order) - 1) * k / bins for k in range(1, bins)]
            bounds = [order[(len(order) - 1) * k // bins] if (len(order) - 1) * k % bins == 0
                      else (order[int(place)] + order[int(place) + 1]) / 2 for k, place in enumerate(places, 1)]
        else:
            bounds = np.linspace(0, 1, bins + 1)[1:-1]
        own = np.searchsorted(bounds, chances)
        plain = [((own == b).sum(), chances[own == b].mean(), truth[own == b].mean()) for b in range(bins) if (own == b).any()]
        close(ours, plain, rtol=1e-12)
        share, chance = calibration_curve(truth, chances, n_bins=bins, strategy="quantile" if by_count else "uniform", pos_label=1) if len(set(truth)) == 2 else (None, None)
        if share is not None:
            same = len(share) == len(ours) and np.allclose(ours[:, 1:], np.column_stack([chance, share]), rtol=1e-12)
            assert same or by_count
            differ += not same
    assert differ < 0.1 * len(all_cases)


def tables(seed):
    rng = np.random.default_rng(seed)
    for index in range(200):
        classes, size = int(rng.integers(3, 8)), int(rng.integers(20, 90))
        truth = np.concatenate([np.arange(classes), rng.integers(0, classes, size=size)])
        chances = rng.dirichlet(np.full(classes, 0.5), size=len(truth))
        if index % 4 == 0:
            chances = rng.multinomial(4, np.full(classes, 1 / classes), size=len(truth)) / 4
        yield classes, int(rng.integers(1, classes)), truth, chances


def test_chance_scores():
    all_cases = list(tables(7))
    lines = run([f"chance_scores {classes} {k} {counts(t)} {matrix(c)}" for classes, k, t, c in all_cases])
    for (classes, k, truth, chances), line in zip(all_cases, lines):
        theirs = [
            metrics.average_precision_score(truth == 1, chances[:, 1]),
            metrics.roc_auc_score(truth, chances, multi_class="ovr"),
            metrics.brier_score_loss(truth, chances, labels=range(classes)),
            metrics.top_k_accuracy_score(truth, chances, k=k, labels=range(classes)),
            metrics.brier_score_loss(truth == 1, chances[:, 1]),
        ]
        close(floats(line), theirs, rtol=1e-11)


def test_two_classes_and_missing_ones():
    truth, ones = np.array([0, 1, 1, 0]), np.array([0.2, 0.9, 0.4, 0.5])
    both = np.column_stack([1 - ones, ones])
    ours = floats(run([f"chance_scores 2 1 {counts(truth)} {matrix(both)}"])[0])
    close(ours[2], 2 * metrics.brier_score_loss(truth, ones))
    close(ours[1], metrics.roc_auc_score(truth, ones))
    assert np.isnan(floats(run([f"chance_scores 3 1 {counts(truth)} {matrix(both)}"])[0])[1])


def test_malformed():
    """Nothing, lists of different lengths, ragged rows and special numbers."""
    rng = np.random.default_rng(8)
    requests = []
    for _ in range(60):
        truth = rng.integers(0, 3, size=rng.integers(0, 9))
        scores = rng.choice(SPECIAL, size=rng.integers(0, 9))
        rows = [rng.choice(SPECIAL, size=rng.integers(0, 4)) for _ in range(rng.integers(0, 9))]
        for request in ("roc_curve 1", "roc_curve 0", "precision_recall_curve", "average_precision", f"thresholds {to_word(0.7)}",
                        "calibration_curve 0 5", "calibration_curve 1 3", "calibration_curve 1 0", "calibration_curve 0 0", "calibration_curve 1 400"):
            requests.append(f"{request} {counts(truth)} {vector(scores)}")
        requests.append(f"chance_scores 3 2 {counts(truth)} {matrix(rows)}")
    lines = run(requests)
    assert not any(line.startswith("unknown") for line in lines)
    empty = run([f"{name} 0 {vector([])}" for name in ("roc_curve 1", "precision_recall_curve", "average_precision", "calibration_curve 0 5", f"thresholds {to_word(1)}")])
    assert floats(empty[0])[0] == math.inf and np.isnan(floats(empty[0])[1:]).all()
    assert list(floats(empty[1])) == [math.inf, 1, 0]
    assert of_word(empty[2]) == 0 and empty[3] == "" and empty[4].startswith("none | none | none")


def test_infinite_scores():
    truth, scores = [1, 0, 1, 0], [math.inf, 0.3, -math.inf, -math.inf]
    ours = floats(run([f"roc_curve 0 {counts(truth)} {vector(scores)}"])[0]).reshape(-1, 3)
    assert ours.tolist() == [[math.inf, 0, 0], [math.inf, 0, 0.5], [0.3, 0.5, 0.5], [-math.inf, 1, 1]]


def test_real_data():
    x, y = load_breast_cancer(return_X_y=True)
    ones = cross_val_predict(GaussianNB(), x[:, :5], y, cv=5, method="predict_proba")[:, 1]
    lines = run([f"{name} {counts(y)} {vector(ones)}" for name in ("roc_curve 1", "average_precision", "calibration_curve 0 10")])
    false_rate, true_rate, thresholds = metrics.roc_curve(y, ones)
    np.testing.assert_array_equal(floats(lines[0]).reshape(-1, 3), np.column_stack([thresholds, false_rate, true_rate]))
    close(of_word(lines[1]), metrics.average_precision_score(y, ones))
    share, chance = calibration_curve(y, ones, n_bins=10)
    close(floats(lines[2]).reshape(-1, 3)[:, 1:], np.column_stack([chance, share]))
    x, y = load_digits(return_X_y=True)
    chances = cross_val_predict(LogisticRegression(C=0.01, max_iter=1000), x, y, cv=3, method="predict_proba")
    ours = floats(run([f"chance_scores 10 2 {counts(y)} {matrix(chances)}"])[0])
    close(ours[1:4], [metrics.roc_auc_score(y, chances, multi_class="ovr"), metrics.brier_score_loss(y, chances), metrics.top_k_accuracy_score(y, chances, k=2)])
