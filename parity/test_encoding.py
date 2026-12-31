"""Targets in the place of categories, against scikit-learn's `TargetEncoder` with the same random folds."""

import math
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from harness import SPECIAL, close, counts, floats, matrix, run, to_word, vector

warnings.filterwarnings("ignore", message=".*TargetEncoder")
warnings.filterwarnings("ignore", message="The least populated class")


def request(kind, rows, labels=(), targets=(), points=(), more=None, classes=0, folds=5, seed=0, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    more = math.nan if more is None else more
    return (f"encode {kind} {to_word(more)} {classes} {folds} {seed} {threads} {width} {matrix(rows)} {counts(labels)} "
            f"{vector(targets)} {matrix(points)}")


def tables():
    for seed in range(60):
        rng = np.random.default_rng(seed)
        size, width = int(rng.integers(10, 200)), int(rng.integers(1, 5))
        rows = rng.integers(0, int(rng.integers(1, 12)), size=(size, width)) / 2.0
        if seed % 3 == 0:
            rows[rng.random(rows.shape) < 0.1] = np.nan
        points = np.vstack([rows, rng.integers(-1, 14, size=(20, width)) / 2.0, np.full((1, width), np.nan)])
        yield seed, rng, rows, points, None if seed % 2 else float(rng.choice([0.0, 0.5, 2.0, 30.0]))


def compare(requests, expected):
    for line, there in zip(run(requests), expected):
        close(floats(line), there, rtol=1e-9, atol=1e-11)


def test_numbers_against_scikit_learn():
    requests, expected = [], []
    for seed, rng, rows, points, more in tables():
        targets, folds = rng.normal(size=len(rows)) + np.nan_to_num(rows[:, 0]), int(rng.integers(2, 7))
        way = TargetEncoder(target_type="continuous", smooth="auto" if more is None else more, cv=folds, random_state=seed)
        there = way.fit_transform(rows, targets)
        requests.append(request("numbers", rows, [], targets, points, more, folds=folds, seed=seed, threads=1 + seed % 3))
        expected.append(np.concatenate([there.ravel(), way.transform(points).ravel()]))
    compare(requests, expected)


@pytest.mark.parametrize("classes", [2, 3, 5])
def test_classes_against_scikit_learn(classes):
    requests, expected = [], []
    for seed, rng, rows, points, more in tables():
        labels, folds = rng.integers(0, classes, len(rows)), int(rng.integers(2, 5))
        labels[:classes] = range(classes)
        if np.bincount(labels).max() < folds:
            continue
        kind = "binary" if classes == 2 else "multiclass"
        way = TargetEncoder(target_type=kind, smooth="auto" if more is None else more, cv=folds, random_state=seed)
        there = way.fit_transform(rows, labels)
        requests.append(request("classes", rows, labels, [], points, more, classes, folds, seed, 1 + seed % 3))
        expected.append(np.concatenate([there.ravel(), way.transform(points).ravel()]))
    compare(requests, expected)


def test_by_its_definition():
    """A row's number comes only from the rows of other folds, by the formula in the documentation."""
    for seed, rng, rows, points, more in tables():
        if more is None or seed > 20:
            continue
        targets = rng.normal(size=len(rows))
        expected = []
        parts = np.empty(len(rows), dtype=int)
        for fold, (_, held) in enumerate(KFold(3, shuffle=True, random_state=seed).split(rows)):
            parts[held] = fold
        for row, part in zip(rows, parts):
            others = parts != part
            middle = targets[others].mean()
            for j, x in enumerate(row):
                same = others & (np.isnan(rows[:, j]) if math.isnan(x) else rows[:, j] == x)
                expected.append((more * middle + targets[same].sum()) / (more + same.sum()) if more + same.sum() else middle)
        found = floats(run([request("numbers", rows, [], targets, [], more, folds=3, seed=seed)])[0])
        close(found, expected, rtol=1e-11, atol=1e-13)


def test_a_category_of_its_own_says_nothing():
    """With a category for each row, the targets themselves would be a perfect column. Cross-fitting makes it a useless one."""
    rng = np.random.default_rng(5)
    rows, labels = np.arange(200.0)[:, None], rng.integers(0, 2, 200)
    found = floats(run([request("classes", rows, labels, [], rows, 0.0, 2, 5)])[0])
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    there = np.empty(200)
    for others, held in folds.split(rows, labels):
        there[held] = labels[others].mean()
    close(found[:200], there, rtol=1e-12)
    # New rows get what all rows say.
    assert (found[200:] == labels).all()


def test_scores_of_unseen_folds():
    rng = np.random.default_rng(6)
    rows = rng.integers(0, 40, size=(400, 3)).astype(float)
    labels = ((rows[:, 0] % 3 + rng.random(400) * 2) > 2).astype(int) + (rows[:, 1] > 30)
    model = make_pipeline(
        TargetEncoder(target_type="multiclass", cv=5, random_state=0), StandardScaler(), LogisticRegression(solver="newton-cholesky", tol=1e-10))
    parts = np.arange(400) % 4
    theirs = cross_val_score(model, rows, labels, cv=[(np.flatnonzero(parts != k), np.flatnonzero(parts == k)) for k in range(4)])
    close(floats(run([request("study", rows, labels, classes=3)])[0]), theirs, rtol=1e-12)


def test_what_can_not_be_learned():
    rows, targets = [[1.0], [2.0], [1.0]], [1.0, 2.0, 3.0]
    answers = run([
        request("numbers", rows, [], targets, folds=1), request("numbers", rows, [], targets, folds=0), request("numbers", rows, [], targets, folds=4),
        request("numbers", rows, [], targets[:2], folds=2), request("numbers", [], [], [], folds=2, width=1),
        request("classes", rows, [0, 1], folds=2, classes=2),
    ])
    assert answers == ["none"] * 6


def test_wild_numbers_and_short_rows():
    """Zeros of both signs are one category, infinities are two, and an item that a row lacks counts as 0."""
    rows = [[0.0], [-0.0], [], [math.inf], [-math.inf], [math.inf], [1e308], [5e-324]]
    targets = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    found = floats(run([request("numbers", rows, [], targets, rows + [[math.nan], [3.0]], 0.0, folds=2)])[0])[8:]
    close(found, [2, 2, 2, 5, 5, 5, 7, 8, 4.5, 4.5], rtol=1e-15)
    rng, requests = np.random.default_rng(1), []
    for seed in range(40):
        rows = rng.choice(SPECIAL, size=(8, 2))
        requests.append(request("numbers", rows, [], rng.choice(SPECIAL, size=8), rows, folds=2, seed=seed))
        requests.append(request("classes", rows, rng.integers(0, 9, size=8), [], rows, folds=2, seed=seed, classes=4))
    assert all(len(line.split()) in (32, 128) for line in run(requests))
