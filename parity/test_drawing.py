"""Settings at random, random search and search by halves, against NumPy, SciPy, scikit-learn and their definitions."""

import numpy as np
import pytest
from scipy.stats import kstest, loguniform
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, PredefinedSplit

from harness import close, counts, floats, matrix, run, same_bits, to_word, vector


def numbers(line):
    return [int(word) for word in line.split()]


@pytest.mark.parametrize("seed", [0, 5, 2**32 - 1])
def test_draws(seed):
    even, log = run([f"draws {seed} even 50 {to_word(-2.0)} {to_word(3.0)}", f"draws {seed} log 50 {to_word(1e-4)} {to_word(100.0)}"])
    random = np.random.RandomState(seed)
    close(floats(" ".join(even.split()[:-1])), random.uniform(-2, 3, 50), rtol=1e-12)
    assert int(even.split()[-1]) == random._bit_generator.random_raw()
    random = np.random.RandomState(seed)
    close(floats(" ".join(log.split()[:-1])), loguniform(1e-4, 100).rvs(50, random_state=random), rtol=1e-12)
    assert int(log.split()[-1]) == random._bit_generator.random_raw()


def test_draws_are_spread_as_promised():
    even, log, whole = run([f"draws 1 even 20000 {to_word(0.0)} {to_word(1.0)}", f"draws 2 log 20000 {to_word(0.01)} {to_word(10.0)}", "draws 3 whole 60000 7 12"])
    assert kstest(floats(" ".join(even.split()[:-1])), "uniform").pvalue > 1e-3
    assert kstest(floats(" ".join(log.split()[:-1])), loguniform(0.01, 10).cdf).pvalue > 1e-3
    values, times = np.unique(numbers(whole)[:-1], return_counts=True)
    assert list(values) == [7, 8, 9, 10, 11, 12] and (abs(times - 10000) < 500).all()


def test_ranges_without_a_sense():
    most = 2**64 - 1
    lines = run([f"draws 0 whole 3 5 5", "draws 0 whole 3 5 2", f"draws 0 whole 3 {most} {most}", f"draws 0 whole 2 0 {most}", f"draws 0 log 2 {to_word(-1.0)} {to_word(1.0)}",
                 f"draws 0 log 2 {to_word(0.0)} {to_word(1.0)}", "draws 0 whole 0 1 2", f"draws 0 even 1 {to_word(np.nan)} {to_word(1.0)}"])
    assert [numbers(line)[:-1] for line in lines[:3]] == [[5, 5, 5], [5, 5, 5], [most, most, most]]
    assert len(numbers(lines[3])) == 3
    assert np.isnan(floats(" ".join(lines[4].split()[:-1]))).all() and np.isnan(floats(lines[7].split()[0])).all()


def test_picks():
    for size, count, line in [(size, count, run([f"draws 9 picks {count} {size}"])[0]) for size, count in ((10, 4), (3, 9), (0, 2), (5, 0))]:
        expected = np.random.RandomState(9).permutation(size)[:count]
        assert numbers(line)[:-1] == list(expected)


ROWS, TARGETS = load_diabetes(return_X_y=True)
STRENGTHS = np.logspace(-4, 3, 20)


def folds_of(size, count):
    folds = np.empty(size, int)
    for fold, (_, held) in enumerate(KFold(count).split(np.zeros(size))):
        folds[held] = fold
    return folds


def test_random_search():
    folds = folds_of(len(ROWS), 4)
    [line] = run([f"random_search 6 7 0 {ROWS.shape[1]} {vector(STRENGTHS)} {matrix(ROWS)} {vector(TARGETS)} 4 {counts(folds)}"])
    places, found = line.split(" | ")
    assert numbers(places) == list(np.random.RandomState(6).permutation(20)[:7])
    theirs = GridSearchCV(Ridge(), {"alpha": STRENGTHS[numbers(places)]}, cv=PredefinedSplit(folds), scoring="neg_mean_squared_error").fit(ROWS, TARGETS)
    best, *rest = found.split()
    assert int(best) == theirs.best_index_
    answers = floats(" ".join(rest))
    close(answers[:7], -theirs.cv_results_["mean_test_score"], rtol=1e-7)
    close(answers[7:], theirs.predict(ROWS), rtol=1e-6)


def halved(strengths, least, factor, order, folds, rows=ROWS, targets=TARGETS):
    [line] = run([f"halving_search 0 {least} {factor} {rows.shape[1]} {vector(strengths)} {matrix(rows)} {vector(targets)} 4 {counts(folds)} {counts(order)}"])
    head, *rounds = line.split(" | ")
    best, fits = head.split()
    parts = [part.split(":") for part in rounds]
    return int(best), fits == "true", [(int(size), numbers(places), floats(means)) for size, places, means in parts]


@pytest.mark.parametrize("least,factor", [(40, 3), (100, 2), (30, 0), (1000, 3)])
def test_halving_search(least, factor):
    order, folds = np.random.default_rng(least).permutation(len(ROWS)), folds_of(len(ROWS), 4)
    best, fits, rounds = halved(STRENGTHS, least, factor, order, folds)
    assert fits
    alive, size, factor = list(range(20)), least, max(factor, 2)
    for number, (used, places, means) in enumerate(rounds):
        some = order[:size]
        assert places == alive and used == min(size, len(ROWS))
        theirs = GridSearchCV(Ridge(), {"alpha": STRENGTHS[alive]}, cv=PredefinedSplit(folds[some]), scoring="neg_mean_squared_error", refit=False)
        scores = -theirs.fit(ROWS[some], TARGETS[some]).cv_results_["mean_test_score"]
        close(means, scores, rtol=1e-7)
        last = len(alive) <= 1 or size >= len(ROWS)
        assert last == (number == len(rounds) - 1)
        if last:
            assert best == alive[int(np.argmin(scores))]
        most = -(-len(alive) // factor)
        alive = [alive[at] for at in sorted(np.argsort(scores, kind="stable")[:most])]
        size *= factor


def test_halving_search_with_odd_requests():
    order, folds = np.arange(len(ROWS)), folds_of(len(ROWS), 4)
    assert halved([], 50, 3, order, folds) == (0, False, [(50, [], pytest.approx([]))])
    best, fits, rounds = halved([1.0], 50, 3, order, folds)
    assert (best, fits, len(rounds)) == (0, True, 1)
    best, fits, rounds = halved([1.0, 0.5], 50, 3, [], folds)  # No rows to test on.
    assert best == 0 and [size for size, _, _ in rounds] == [0]
    best, fits, rounds = halved([1.0, 1.0, 1.0, 1.0], 50, 2, order, folds)  # Draws go to the first.
    assert best == 0 and [places for _, places, _ in rounds] == [[0, 1, 2, 3], [0, 1], [0]]
    huge = 2**64 - 1
    assert len(halved([1.0, 0.5], huge, huge, order, folds)[2]) == 1
