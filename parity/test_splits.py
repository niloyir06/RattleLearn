"""Splits by time and by group, stratified and repeated ones, and what is scored on them, against `sklearn.model_selection`."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, KFold, RepeatedKFold, RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit, cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB

from harness import close, counts, floats, matrix, of_word, run, vector


def numbers(line):
    return [int(word) for word in line.split()]


def splits_of(line):
    """The pairs of row numbers in an answer."""
    return [tuple(numbers(side) for side in part.split(":")) for part in line.split("|")]


def same_splits(line, theirs):
    assert splits_of(line) == [(list(train), list(test)) for train, test in theirs]


def written(splits):
    return " ".join([str(len(splits))] + [f"{counts(train)} {counts(test)}" for train, test in splits])


def test_time_series():
    rng = np.random.default_rng(0)
    asked = [(int(rng.integers(0, 60)), int(rng.integers(2, 9)), *(int(rng.choice([0, rng.integers(0, 9)])) for _ in range(3))) for _ in range(600)]
    refused = 0
    for (size, count, test, gap, most), line in zip(asked, run(["time_splits " + " ".join(map(str, one)) for one in asked])):
        theirs = TimeSeriesSplit(count, test_size=test or None, gap=gap, max_train_size=most or None)
        try:
            expected = list(theirs.split(np.zeros((size, 1))))
        except ValueError:
            assert line == "none"
            refused += 1
            continue
        same_splits(line, expected)
        for train, held in splits_of(line):
            assert max(train) + gap < min(held)
    assert 50 < refused < 400


def test_time_series_of_huge_sizes():
    most = 2**64 - 1
    lines = run([f"time_splits 5 {most} 1 0 0", f"time_splits 5 2 {most} 0 0", f"time_splits 5 2 1 {most} 0", "time_splits 5 0 1 0 0", f"time_splits 5 2 1 0 {most}",
                 "time_splits 0 3 0 0 0", "time_splits 9 1 4 0 0"])
    assert lines[:4] == ["none"] * 4 and lines[5] == "none"
    same_splits(lines[4], TimeSeriesSplit(2, test_size=1).split(np.zeros(5)))
    assert splits_of(lines[6]) == [([0, 1, 2, 3, 4], [5, 6, 7, 8])]


def test_group_folds():
    rng = np.random.default_rng(1)
    asked = []
    for index in range(200):
        size, kinds = int(rng.integers(5, 200)), int(rng.integers(2, 60))
        groups = rng.integers(0, kinds, size) * (1 if index % 3 else 2**57)  # Not only the numbers from 0 on.
        asked.append((int(rng.integers(2, 1 + len(np.unique(groups)))) if len(np.unique(groups)) > 1 else 1, groups))
    for (count, groups), line in zip(asked, run([f"group_folds {count} {counts(groups)}" for count, groups in asked])):
        ours = np.array(numbers(line))
        for group in np.unique(groups):
            assert len(set(ours[groups == group])) == 1
        if count < 2:
            continue
        theirs = np.empty(len(groups), int)
        for fold, (_, held) in enumerate(GroupKFold(count).split(groups, groups=groups)):
            theirs[held] = fold
        # NumPy's sort puts groups of the same size in some order if there are more than 16. The sizes of the folds don't depend on it.
        assert (np.bincount(ours, minlength=count) == np.bincount(theirs, minlength=count)).all()
        if len(np.unique(groups)) <= 16:
            assert (ours == theirs).all()


def test_group_folds_that_scikit_learn_refuses():
    lines = run(["group_folds 3 0", "group_folds 0 3 7 7 1", "group_folds 5 3 7 7 1", "group_folds 1 3 7 7 1"])
    assert [numbers(line) for line in lines] == [[], [0, 0, 0], [0, 0, 1], [0, 0, 0]]


def by_definition(labels, groups, count):
    """The folds, worked out group by group."""
    kinds, own, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    classes, places, totals = np.unique(labels, return_inverse=True, return_counts=True)
    rows = np.zeros((len(kinds), len(classes)))
    np.add.at(rows, (own, places), 1)
    held, loads, folds = np.zeros((count, len(classes))), np.zeros(count), np.zeros(len(kinds), int)
    for group in sorted(range(len(kinds)), key=lambda one: (-sizes[one], -one)):
        costs = np.round((held * rows[group] / totals**2).sum(axis=1), 13)
        fold = min(range(count), key=lambda one: (costs[one], loads[one], one))
        held[fold] += rows[group]
        loads[fold] += sizes[group]
        folds[group] = fold
    return folds[own]


def unevenness(labels, folds, count):
    """How much the shares of the classes differ between the folds, which is what scikit-learn makes small."""
    shares = np.array([[np.sum((labels == one) & (folds == fold)) / np.sum(labels == one) for one in np.unique(labels)] for fold in range(count)])
    return shares.std(axis=0).mean()


def test_stratified_group_folds():
    rng = np.random.default_rng(5)
    asked = []
    for index in range(200):
        kinds, classes, count = int(rng.integers(6, 80)), int(rng.integers(2, 6)), int(rng.integers(2, 6))
        groups = rng.integers(0, kinds, int(rng.integers(100, 600)))
        if index % 2:
            labels = rng.integers(0, classes, len(groups))
        else:
            labels = rng.integers(0, classes, kinds)[groups]  # All rows of a group are of one class.
        asked.append((count, labels, groups))
    ours, theirs, same = [], [], 0
    for (count, labels, groups), line in zip(asked, run([f"stratified_group_folds {c} {counts(l)} {counts(g)}" for c, l, g in asked])):
        folds = np.array(numbers(line))
        for group in np.unique(groups):
            assert len(set(folds[groups == group])) == 1
        same += (folds == by_definition(labels, groups, count)).all()
        others = np.empty(len(groups), int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for fold, (_, held) in enumerate(StratifiedGroupKFold(count).split(groups, labels, groups)):
                others[held] = fold
        ours.append(unevenness(labels, folds, count))
        theirs.append(unevenness(labels, others, count))
    assert same >= 190, same  # The rest are ties that a rounding error decides.
    assert np.mean(ours) <= 1.05 * np.mean(theirs), (np.mean(ours), np.mean(theirs))


def test_stratified_group_folds_at_the_edges():
    lines = run([
        "stratified_group_folds 3 0 0", "stratified_group_folds 0 2 0 1 2 4 4", "stratified_group_folds 5 2 0 1 2 4 9",
        "stratified_group_folds 2 1 0 3 4 9 4", "stratified_group_folds 2 3 0 0 1 1 4",
    ])
    assert [len(numbers(line)) for line in lines] == [0, 2, 2, 3, 1]


def test_splits_of_folds():
    folds = [2, 0, 1, 1, 0, 5]
    [line] = run([f"fold_splits 3 {counts(folds)}"])
    assert splits_of(line) == [([row for row, own in enumerate(folds) if own != fold], [row for row, own in enumerate(folds) if own == fold]) for fold in range(3)]


def test_stratified_held_out():
    rng = np.random.default_rng(2)
    asked = []
    for _ in range(300):
        labels = rng.choice(int(rng.integers(1, 7)), size=int(rng.integers(0, 150))) * 10
        asked.append((int(rng.integers(0, 2**32)), int(rng.integers(0, len(labels) + 5)), labels))
    seen = set()
    for (seed, held, labels), line in zip(asked, run([f"stratified_held_out {seed} {held} {counts(labels)}" for seed, held, labels in asked])):
        *sides, after = numbers(line)
        sides, held = np.array(sides, int), min(held, len(labels))
        assert set(sides) <= {0, 1} and (sides == 0).sum() == held
        for label in np.unique(labels):
            share = (labels == label).sum() * held / len(labels)
            assert abs(((labels == label) & (sides == 0)).sum() - share) < 1
        theirs = np.random.RandomState(seed)
        theirs.permutation(len(labels))
        assert after == theirs._bit_generator.random_raw()
        seen.add(tuple(sides))
    # Each row is held out about as often as any other of its class, and different seeds hold out different rows.
    labels = np.repeat([0, 1], [30, 10])
    sides = np.array([numbers(line)[:-1] for line in run([f"stratified_held_out {seed} 12 {counts(labels)}" for seed in range(2000)])])
    assert (np.abs((sides == 0).mean(axis=0) - 0.3) < 0.05).all() and len(np.unique(sides, axis=0)) > 1900


def test_stratified_like_scikit_learn():
    """`train_test_split` holds out as many rows of each class, up to the choice of who gets the rest."""
    labels = load_breast_cancer(return_X_y=True)[1]
    [line] = run([f"stratified_held_out 3 143 {counts(labels)}"])
    ours = np.bincount(labels[np.array(numbers(line)[:-1]) == 0])
    _, held = train_test_split(labels, test_size=143, stratify=labels, random_state=3)
    assert (np.abs(ours - np.bincount(held)) <= 1).all()


@pytest.mark.parametrize("seed", [0, 7, 2**32 - 1])
def test_repeated(seed):
    labels = np.random.default_rng(seed).integers(0, 3, 47)
    folds, strata = run([f"repeated_folds {seed} 4 3 47", f"repeated_strata {seed} 4 3 {counts(labels)}"])
    parts = folds.rsplit("|", 1)
    same_splits(parts[0], RepeatedKFold(n_splits=4, n_repeats=3, random_state=seed).split(labels))
    # scikit-learn's folds of the same rounds, one generator for all of them.
    random = np.random.RandomState(seed)
    expected = []
    for _ in range(3):
        round_of = np.empty(47, int)
        for fold, (_, held) in enumerate(StratifiedKFold(4, shuffle=True, random_state=random).split(labels, labels)):
            round_of[held] = fold
        expected.extend(round_of)
    ours, after = strata.split("|")
    assert numbers(ours) == expected and int(after) == random._bit_generator.random_raw()
    theirs = list(RepeatedStratifiedKFold(n_splits=4, n_repeats=3, random_state=seed).split(labels, labels))
    ours = np.array(numbers(ours)).reshape(3, 47)
    assert all((np.flatnonzero(ours[at // 4] == at % 4) == held).all() for at, (_, held) in enumerate(theirs))


def test_gathered():
    assert list(floats(run([f"gathered {vector([5, 6, 7])} {counts([2, 0, 3, 2, 99])}"])[0])) == [7, 5, 7]


@pytest.mark.parametrize("cv", [TimeSeriesSplit(4), TimeSeriesSplit(3, test_size=40, gap=5, max_train_size=90), RepeatedKFold(n_splits=3, n_repeats=2, random_state=1)])
def test_searches(cv):
    rows, targets = load_diabetes(return_X_y=True)
    splits = list(cv.split(rows))
    strengths = [1e-3, 0.1, 10.0]
    line = run([f"search_splits {rows.shape[1]} {vector(strengths)} {matrix(rows)} {vector(targets)} {written(splits)}"])[0].split()
    theirs = GridSearchCV(Ridge(), {"alpha": strengths}, cv=splits, scoring="neg_mean_squared_error").fit(rows, targets)
    assert int(line[0]) == theirs.best_index_
    answers = floats(" ".join(line[1:]))
    close(answers[:3], -theirs.cv_results_["mean_test_score"], rtol=1e-7)
    close(answers[3:], theirs.predict(rows), rtol=1e-6)


def test_scores_of_chances():
    rows, labels = load_breast_cancer(return_X_y=True)
    rows = rows[:, :6]
    groups = np.random.default_rng(4).integers(0, 40, len(rows))
    splits = list(GroupKFold(5).split(rows, labels, groups))
    line = run([f"score_chances 6 {matrix(rows)} {counts(labels)} {written(splits)}"])[0].split()
    # Of two classes, the library adds the squares of both, as scikit-learn does for more than two.
    briers = -2 * cross_val_score(GaussianNB(), rows, labels, cv=splits, scoring="neg_brier_score")
    close(floats(" ".join(line[:5])), briers, rtol=1e-8)
    close(of_word(line[5]), briers.mean(), rtol=1e-8)
    assert line[6] == "true"
    close(floats(" ".join(line[7:])), cross_val_score(GaussianNB(), rows, labels, cv=splits), rtol=1e-12)


def test_the_test_rows_cannot_change_the_model():
    """What `unseen` proves: with other values in the test rows, the scores on the same other rows stay as they are."""
    rng = np.random.default_rng(5)
    rows, targets = rng.normal(size=(40, 3)), rng.normal(size=40)
    split = [(list(range(20)), list(range(20, 30)))]
    others = rows.copy()
    others[30:] = np.nan  # On neither side.
    first, second = run([f"search_splits 3 {vector([1.0])} {matrix(x)} {vector(targets)} {written(split)}" for x in (rows, others)])
    assert first.split()[1] == second.split()[1]
