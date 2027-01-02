"""Whole fits on several threads: the answers have to be the same to the bit for any number of them, and those of scikit-learn."""

import math

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import GridSearchCV, PredefinedSplit, cross_val_score
from sklearn.naive_bayes import GaussianNB

from harness import close, counts, floats, matrix, run, vector

KINDS = ["cross", "searches", "splits", "drawn", "importance", "team"]
THREADS = [1, 2, 3, 4, 7, 40]


def request(kind, threads, rows, labels, targets, weights, folds, count, order, width=None, classes=None, seed=5):
    width = (len(rows[0]) if len(rows) else 0) if width is None else width
    classes = max(labels, default=0) + 1 if classes is None else classes
    return (f"shared {kind} {threads} {count} {width} {classes} {seed} {matrix(rows)} {counts(labels)} {vector(targets)} {vector(weights)}"
            f" {counts(folds)} {counts(order)}")


def same_for_any(kind, *args, **options):
    """The answers without threads, after it was checked that no number of them changes any."""
    plain, *others = run([request(kind, threads, *args, **options) for threads in [0, *THREADS]])
    for threads, other in zip(THREADS, others):
        assert other == plain, (kind, threads)
    return plain


def table(load, size, seed):
    data, labels = load(return_X_y=True)
    rng = np.random.default_rng(seed)
    places = rng.permutation(len(data))[:size]
    rows = data[places]
    return rows, labels[places].astype(int), rows @ rng.normal(size=rows.shape[1]) + rng.normal(size=size), rng.uniform(0.1, 3, size), rng


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("load, count", [(load_iris, 5), (load_wine, 3), (load_breast_cancer, 4)])
def test_no_number_of_threads_changes_an_answer(kind, load, count):
    rows, labels, targets, weights, rng = table(load, 120, count)
    folds, order = rng.permutation(np.arange(120) % count), rng.permutation(120)
    line = same_for_any(kind, rows, labels, targets, weights, folds, count, order)
    parts = line.split(" | ")
    if kind != "drawn":
        assert "none" not in line
    # They do depend on what they are asked, so that this test can't pass with constants.
    other = run([request(kind, 0, rows + 1 * (rows > rows.mean()), labels, targets, weights, folds, count, order)])[0]
    assert len(parts) == len(other.split(" | ")) and other != line


@pytest.mark.parametrize("kind", KINDS)
def test_odd_tables(kind):
    rng = np.random.default_rng(1)
    rows = rng.normal(size=(24, 3))
    labels, targets, weights = rng.integers(0, 2, 24), rng.normal(size=24), rng.uniform(0.1, 2, 24)
    folds, order = np.arange(24) % 4, np.arange(24)
    holes, big = rows.copy(), rows.copy()
    holes[3, 1], big[5, 2] = math.nan, 1e200
    ragged = [row[:1 + i % 3] for i, row in enumerate(rows.tolist())]
    cases = [
        (holes, labels, targets, weights, folds, 4, order),
        (big, labels, targets, weights, folds, 4, order),
        (ragged, labels, targets, weights, folds, 4, order),
        # No folds, one, more than there are, and folds that some rows aren't in.
        (rows, labels, targets, weights, folds, 0, order),
        (rows, labels, targets, weights, folds, 1, order),
        (rows, labels, targets, weights, folds, 9, order),
        (rows, labels, targets, weights, folds[:10], 4, order[:7]),
        (rows, labels, targets, weights, folds * 3, 3, order + 20),
        # Weights that can't be used, and too few of everything.
        (rows, labels, targets, -weights, folds, 4, order),
        (rows, labels, targets, weights[:5], folds, 4, order),
        (rows, labels[:9], targets[:11], weights, folds, 4, order),
        (rows, np.zeros(24, int), targets, weights * 0, folds, 4, order),
    ]
    for case in cases:
        same_for_any(kind, *case, width=3, classes=2)
    same_for_any(kind, [], [], [], [], [], 3, [], width=3, classes=2)
    same_for_any(kind, rows, labels, targets, weights, folds, 4, order, width=0, classes=0)


def test_searches_and_scores_are_those_of_scikit_learn():
    rows, targets = load_diabetes(return_X_y=True)
    rows, targets = rows[:200] * 20, targets[:200]
    rng = np.random.default_rng(3)
    folds, weights = rng.permutation(np.arange(200) % 5), rng.uniform(0.2, 3, 200)
    labels = (targets > np.median(targets)).astype(int)
    given = (rows, labels, targets, weights, folds, 5, np.arange(200))
    cross, search = run([request(kind, 4, *given) for kind in ("cross", "searches")])
    split = PredefinedSplit(folds)
    lines = [floats(part) for part in cross.split(" | ")]
    close(lines[0], cross_val_score(GaussianNB(), rows, labels, cv=split))
    close(lines[1], -cross_val_score(Ridge(alpha=1.0), rows, targets, cv=split, scoring="neg_mean_squared_error"), rtol=1e-7)
    strengths = [0.01, 1.0, 100.0, 10.0, 1e4]
    scorer = make_scorer(mean_squared_error, greater_is_better=False)
    theirs = GridSearchCV(Ridge(), {"alpha": strengths}, cv=split, scoring=scorer, n_jobs=2).fit(rows, targets)
    best, *numbers = search.split(" | ")[0].split()
    assert int(best) == theirs.best_index_
    ours = floats(" ".join(numbers))
    close(ours[:5], -theirs.cv_results_["mean_test_score"], rtol=1e-7)
    close(ours[5:], theirs.predict(rows), rtol=1e-6)
