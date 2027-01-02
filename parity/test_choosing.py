"""Choosing columns, against scikit-learn and against plain Python where scikit-learn is less exact."""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.feature_selection import (
    SelectFromModel, SelectKBest, VarianceThreshold, chi2, f_classif, f_regression,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from harness import close, counts, floats, matrix, of_word, ragged, run, same_bits, to_word, vector, wild

LABELED = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


def request(way, kind, rows, labels=(), targets=(), number=0.0, classes=None, width=None, threads=2):
    width = len(rows[0]) if width is None else width
    classes = (max(labels) + 1 if len(labels) else 0) if classes is None else classes
    return f"choose {way} {kind} {to_word(number)} {classes} {threads} {width} {matrix(rows)} {counts(labels)} {vector(targets)}"


def places(line):
    if line == "none":
        return None
    words = [int(word) for word in line.split()]
    assert words[0] == len(words) - 1
    return words[1:]


def best_places(scores, most):
    """The greatest scores, the later of equal ones first, and a NaN below all others."""
    order = sorted(range(len(scores)), key=lambda j: (-math.inf if math.isnan(scores[j]) else scores[j], not math.isnan(scores[j]), j))
    return sorted(order[max(0, len(order) - most):])


def exact_ratio(column, labels):
    """The F value of an analysis of variance in fractions, so without any rounding."""
    xs = [Fraction(float(x)) for x in column]
    kinds = sorted(set(labels))
    groups = [[x for x, label in zip(xs, labels) if label == kind] for kind in kinds]
    middle = sum(xs) / len(xs)
    means = [sum(group) / len(group) for group in groups]
    between = sum(len(group) * (mean - middle) ** 2 for group, mean in zip(groups, means))
    within = sum((x - mean) ** 2 for group, mean in zip(groups, means) for x in group)
    if within == 0:
        return math.nan if between == 0 else math.inf
    return float(between / (len(kinds) - 1) / (within / (len(xs) - len(kinds))))


def exact_line(column, targets):
    xs, ys = ([Fraction(float(x)) for x in items] for items in (column, targets))
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    wide = sum((x - mx) ** 2 for x in xs)
    if wide == 0:
        return math.nan
    both = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    left = sum((y - my) ** 2 for y in ys) - both * both / wide
    return float(both * both / wide / (left / (n - 2)))


@pytest.mark.parametrize("name", LABELED)
def test_class_scores_on_real_data(name):
    rows, labels = LABELED[name](return_X_y=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ratios, gaps = f_classif(rows, labels)[0], chi2(rows, labels)[0]
    constant = np.ptp(rows, axis=0) == 0
    first, second = run([request("scores", "classes", rows, labels), request("scores", "counts", rows, labels)])
    assert np.isnan(floats(first)[constant]).all()
    close(floats(first)[~constant], ratios[~constant], rtol=1e-8)
    close(floats(second), gaps, rtol=1e-9)
    for most in (0, 1, 3, rows.shape[1] - 1, rows.shape[1], rows.shape[1] + 5):
        line, = run([request("best", "classes", rows, labels, number=most)])
        assert places(line) == best_places(floats(first), most)
        if 0 < most <= (~constant).sum():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assert places(line) == list(SelectKBest(f_classif, k=most).fit(rows, labels).get_support(indices=True))


def test_line_scores_on_real_data():
    rows, targets = load_diabetes(return_X_y=True)
    line, best = run([request("scores", "lines", rows, targets=targets), request("best", "lines", rows, targets=targets, number=4)])
    close(floats(line), f_regression(rows, targets)[0], rtol=1e-9)
    assert places(best) == list(SelectKBest(f_regression, k=4).fit(rows, targets).get_support(indices=True))


def test_scores_against_fractions():
    rng = np.random.default_rng(3)
    requests, expected, slacks = [], [], []
    for index in range(60):
        n, width, classes = int(rng.integers(5, 40)), int(rng.integers(1, 6)), int(rng.integers(2, 5))
        scale = 10.0 ** rng.integers(-60, 60)
        rows = rng.normal(size=(n, width)) * scale + (scale * 1000 if index % 3 == 0 else 0)
        labels = rng.integers(0, classes, size=n)
        labels[:2] = [0, 1]
        rows[:, 0] += labels * scale
        targets = rows[:, 0] * 3 + rng.normal(size=n) * scale
        requests += [request("scores", "classes", rows, labels), request("scores", "lines", rows, targets=targets)]
        expected += [[exact_ratio(column, labels) for column in rows.T], [exact_line(column, targets) for column in rows.T]]
        slacks += [1e-8 if index % 3 == 0 else 1e-10] * 2
    for line, want, slack in zip(run(requests), expected, slacks):
        close(floats(line), want, rtol=slack)


def test_line_scores_by_threads_and_columns():
    """A column's score doesn't depend on the columns beside it, nor on the threads, and short rows count as having zeros."""
    rng = np.random.default_rng(8)
    for index in range(40):
        size, width = int(rng.integers(1, 40)), int(rng.integers(1, 12))
        rows, targets = ragged(rng, wild(rng, size, width), width), rng.normal(size=size)
        full = [[row[j] if j < len(row) else 0.0 for j in range(width)] for row in rows]
        lines = run([request("scores", "lines", rows, targets=targets, width=width, threads=threads) for threads in (0, 1, 2, 3, 7, 40)]
                    + [request("scores", "lines", [[row[j]] for row in full], targets=targets) for j in range(width)])
        for line in lines[1:6]:
            same_bits(floats(line), floats(lines[0]))
        same_bits(np.concatenate([floats(line) for line in lines[6:]]), floats(lines[0]))


def test_columns_of_equal_numbers_never_look_good():
    """scikit-learn gives some of these a large F value by rounding errors alone."""
    rng = np.random.default_rng(4)
    for value in (0.1, 1 / 3, 1e300, 5e-324, 123.456, -0.0):
        rows = np.column_stack([np.full(50, value), rng.normal(size=50), np.full(50, value * 3)])
        labels, targets = rng.integers(0, 3, size=50), rng.normal(size=50)
        lines = run([request("scores", "classes", rows, labels), request("scores", "lines", rows, targets=targets),
                     request("best", "classes", rows, labels, number=1), request("best", "lines", rows, targets=targets, number=1),
                     f"varying {to_word(0)} 3 {matrix(rows)}"])
        for line in lines[:2]:
            assert [math.isnan(x) for x in floats(line)] == [True, False, True]
        assert places(lines[2]) == places(lines[3]) == [1]
        assert lines[4].split()[:2] == ["1", "1"]


def test_ties_absent_classes_and_what_is_missing():
    rng = np.random.default_rng(5)
    half = rng.integers(0, 3, size=(40, 3)).astype(float)
    rows, labels = np.column_stack([half, half]), rng.integers(0, 3, size=40)
    scores, *lines, gaps, nothing, short, empty, thin = run(
        [request("scores", "classes", rows, labels)]
        + [request("best", "classes", rows, labels, number=most) for most in range(8)]
        + [request("scores", "classes", rows, labels * 2, classes=9),
           request("scores", "classes", rows, labels, classes=0),
           request("scores", "classes", rows, labels[:-1]),
           request("scores", "classes", [], [], classes=2, width=3),
           request("scores", "classes", rows, labels, width=0)])
    values = floats(scores)
    same_bits(values[:3], values[3:])
    for most, line in enumerate(lines):
        assert places(line) == best_places(values, most)
        if 0 < most < 7:
            assert places(line) == list(SelectKBest(f_classif, k=most).fit(rows, labels).get_support(indices=True))
    same_bits(floats(gaps), values)
    assert np.isnan(floats(nothing)).all() and short == "none" and np.isnan(floats(empty)).all() and thin == ""


def test_counts_with_negative_numbers_and_absent_classes():
    rng = np.random.default_rng(6)
    rows = rng.poisson(2.0, size=(60, 5)).astype(float)
    labels = rng.integers(0, 3, size=60)
    wrong = rows.copy()
    wrong[7, 2] = -1.0
    rows[:, 4] = 0.0
    first, absent, second = run([request("scores", "counts", rows, labels), request("scores", "counts", rows, labels * 2 + 1),
                                 request("scores", "counts", wrong, labels)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = chi2(rows, labels)[0]
    close(floats(first), expected, rtol=1e-12)
    close(floats(absent), expected, rtol=1e-12)
    assert [math.isnan(x) for x in floats(second)] == [False, False, True, False, False]


def test_columns_that_vary():
    rng = np.random.default_rng(7)
    requests, expected = [], []
    for _ in range(60):
        n, width = int(rng.integers(1, 30)), int(rng.integers(1, 7))
        rows = rng.integers(0, 3, size=(n, width)) * 0.1 + rng.normal(size=width)
        rows[:, rng.integers(0, width)] = 0.7
        rows[rng.random(size=rows.shape) < 0.1] = math.nan
        for limit in (0.0, 0.005, 0.01):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    kept = VarianceThreshold(limit).fit(rows).get_support(indices=True)
                except ValueError:
                    kept = np.array([], dtype=int)
            # If a column has holes, scikit-learn doesn't notice that its other numbers are equal, and a variance that is
            # nothing but a rounding error is above 0.
            if limit == 0:
                kept = [j for j in kept if len(set(rows[~np.isnan(rows[:, j]), j])) > 1]
            requests.append(f"varying {to_word(limit)} {width} {matrix(rows)}")
            expected.append((kept, rows[:, kept]))
    for line, (kept, changed) in zip(run(requests), expected):
        words = line.split()
        size = int(words[0])
        assert [int(word) for word in words[1:1 + size]] == list(kept)
        same_bits([of_word(word) for word in words[1 + size:]], changed.ravel())


def test_what_a_model_goes_by():
    rows, labels = load_wine(return_X_y=True)
    rows = StandardScaler().fit_transform(rows)
    numbers, targets = load_diabetes(return_X_y=True)
    numbers = StandardScaler().fit_transform(numbers)
    many = LogisticRegression(C=1.0, tol=1e-12, solver="newton-cg", max_iter=10000).fit(rows, labels)
    two = LogisticRegression(C=1.0, tol=1e-12, solver="newton-cg", max_iter=10000).fit(rows, labels == 1)
    line = Ridge(alpha=1.0).fit(numbers, targets)
    ones = (labels == 1).astype(int)
    for kind, x, extra, model, y in (("multinomial", rows, dict(labels=labels), many, labels), ("logistic", rows, dict(labels=ones), two, ones),
                                     ("ridge", numbers, dict(targets=targets), line, targets)):
        scores, mean, median, fixed = run([request("scores", kind, x, **extra), request("mean", kind, x, number=1.0, **extra),
                                           request("median", kind, x, number=1.25, **extra), request("fixed", kind, x, number=0.3, **extra)])
        weights = np.atleast_2d(model.coef_)
        close(floats(scores), np.abs(weights).sum(axis=0), rtol=1e-6, atol=1e-7)
        for line_, threshold in ((mean, "mean"), (median, "1.25*median"), (fixed, 0.3)):
            choice = SelectFromModel(model, threshold=threshold, prefit=True, norm_order=1)
            assert places(line_) == [j for j, kept in enumerate(choice.get_support()) if kept]


def test_what_shuffles_say():
    rows, labels = load_breast_cancer(return_X_y=True)
    rows = StandardScaler().fit_transform(rows)[:, :8]
    model = LogisticRegression(C=1.0, tol=1e-12, solver="newton-cg", max_iter=10000).fit(rows, labels)
    line, = run([request("scores", "shuffles", rows, labels)])
    # The library takes the seed that scikit-learn draws from its own for all columns.
    expected = [permutation_importance(model, rows, labels, n_repeats=3, random_state=seed).importances_mean for seed in range(3)]
    close(floats(line), np.mean(expected, axis=0), atol=0.05)
    assert np.argmax(floats(line)) == np.argmax(np.mean(expected, axis=0))


def test_a_cross_validation_chooses_anew_in_each_fold():
    rng = np.random.default_rng(8)
    rows, labels = rng.normal(size=(60, 400)), np.arange(60) % 2
    folds = np.zeros(60, dtype=int)
    for index, (_, held) in enumerate(StratifiedKFold(5).split(rows, labels)):
        folds[held] = index
    line, = run([f"choose-study 5 2 5 400 {counts(folds)} {matrix(rows)} {counts(labels)}"])
    ours = floats(line)
    model = make_pipeline(SelectKBest(f_classif, k=5), StandardScaler(), LogisticRegression(C=2.0, tol=1e-12, solver="newton-cholesky"))
    expected = []
    for fold in range(5):
        train = folds != fold
        expected.append((model.fit(rows[train], labels[train]).predict(rows[~train]) == labels[~train]).mean())
    close(ours[:5], expected)
    # There is nothing to learn here. Columns that were chosen by all rows would make it look as if there were.
    assert np.mean(ours[:5]) < 0.7
    chances = model.fit(rows, labels).predict_proba(rows)
    # Two lines share the penalty, so `C` is twice as great for scikit-learn's single one.
    close(ours[5:], chances.ravel(), rtol=1e-5, atol=1e-6)


def test_wild_and_ragged_rows():
    rng = np.random.default_rng(9)
    requests = []
    for _ in range(80):
        n, width = int(rng.integers(0, 12)), int(rng.integers(0, 6))
        rows = ragged(rng, wild(rng, n, width), width)
        labels, targets = rng.integers(0, 3, size=n), rng.normal(size=n)
        for kind in ("classes", "counts", "lines", "ridge", "logistic"):
            for way in ("scores", "best", "mean"):
                requests.append(request(way, kind, rows, labels, targets, number=2.0, classes=3, width=width))
        requests.append(f"varying {to_word(0)} {width} {matrix(rows)}")
    lines = run(requests)
    alone = run([one.replace(" 3 2 ", " 3 1 ", 1) if one.startswith("choose") else one for one in requests])
    assert lines == alone
