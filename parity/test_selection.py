"""Folds, pipelines and cross-validation, against `sklearn.model_selection` and `sklearn.pipeline`."""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, PredefinedSplit, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from harness import close, counts, floats, matrix, of_word, run, vector


def labels_of(split, size):
    folds = np.full(size, -1)
    for fold, (_, held) in enumerate(split):
        folds[held] = fold
    return list(folds)


def numbers(line):
    return [int(word) for word in line.split()]


CUTS = [(2, 2), (5, 2), (7, 7), (10, 3), (11, 5), (100, 7), (150, 5), (1000, 10)]


def test_folds():
    for (size, count), line in zip(CUTS, run([f"folds {size} {count}" for size, count in CUTS])):
        assert numbers(line) == labels_of(KFold(count).split(np.zeros(size)), size)


@pytest.mark.parametrize("seed", [0, 1, 42, 2**32 - 1])
def test_shuffled_folds_and_held_out_rows(seed):
    lines = run([f"{name} {seed} {size} {count}" for size, count in CUTS for name in ("shuffled_folds", "held_out")])
    for (size, count), folds, held in zip(CUTS, lines[::2], lines[1::2]):
        assert numbers(folds)[:-1] == labels_of(KFold(count, shuffle=True, random_state=seed).split(np.zeros(size)), size)
        if count < size:
            _, test = train_test_split(np.arange(size), test_size=count, random_state=seed)
            assert [row for row, side in enumerate(numbers(held)[:-1]) if side == 0] == sorted(test)
        after = np.random.RandomState(seed)
        after.permutation(size)
        assert numbers(folds)[-1] == numbers(held)[-1] == after._bit_generator.random_raw()


def test_folds_that_scikit_learn_refuses():
    lines = run(["folds 0 0", "folds 5 0", "folds 0 3", "folds 3 5", "folds 4 1", "held_out 1 3 5", "held_out 1 3 0"])
    assert [numbers(line) for line in lines[:5]] == [[], [], [], [0, 1, 2], [0, 0, 0, 0]]
    assert [numbers(line)[:-1] for line in lines[5:]] == [[0, 0, 0], [1, 1, 1]]


def test_placed_and_picked_by_their_definitions():
    rng, requests, expected = np.random.default_rng(3), [], []
    for _ in range(300):
        labels = rng.integers(0, 4, size=rng.integers(0, 12))
        order = rng.integers(0, 14, size=rng.integers(0, 14))
        out = [0] * len(labels)
        for at, label in zip(order, labels):
            if at < len(out):
                out[at] = int(label)
        requests.append(f"placed {counts(order)} {counts(labels)}")
        expected.append(out)
        items, fold, inside = rng.normal(size=rng.integers(0, 12)), rng.integers(0, 4), rng.integers(0, 2)
        requests.append(f"picked {fold} {inside} {counts(labels)} {vector(items)}")
        expected.append([x for label, x in zip(labels, items) if (label == fold) == bool(inside)])
    for index, (line, want) in enumerate(zip(run(requests), expected)):
        assert (list(floats(line)) if index % 2 else numbers(line)) == want


BEFORE = {"plain": [], "standard": [StandardScaler()], "ranged": [MinMaxScaler(feature_range=(-1, 2))]}

# The name of a model, its whole settings, its other settings, scikit-learn's model, and its score.
CLASSIFIERS = [
    ("logistic", [60], [0.7, 1e-9], LogisticRegression(C=0.7, tol=1e-10, max_iter=5000)),
    ("neighbors", [2, 5, 2], [], KNeighborsClassifier(5, algorithm="brute")),
    ("bayes", [2], [1e-9], GaussianNB()),
    ("tree", [2, 4], [], None),
]
REGRESSORS = [
    ("ridge", [2], [0.5, 1e-9], Ridge(0.5, solver="cholesky"), "r2"),
    ("ridge-mse", [1], [2.0, 1e-9], Ridge(2.0, solver="cholesky"), "neg_mean_squared_error"),
    ("neighbors-mean", [4, 3], [], KNeighborsRegressor(4, algorithm="brute"), "r2"),
]


def request(before, name, whole, others, width, count, folds, rows, points, labels, targets):
    return " ".join(["study", before, name, counts(whole), vector(others), str(width), str(count), counts(folds),
                     matrix(rows), matrix(points), counts(labels), vector(targets)])


def data(seed):
    rng = np.random.default_rng(seed)
    size, width, count = int(rng.integers(40, 160)), int(rng.integers(1, 7)), int(rng.integers(2, 7))
    rows = rng.normal(size=(size, width)) * 10.0 ** rng.integers(-1, 2, size=width) + rng.normal(size=width)
    weights = rng.normal(size=width) / rows.std(axis=0)
    height = (rows - rows.mean(axis=0)) @ weights
    labels = (height + rng.normal(size=size) > 0).astype(int)
    targets = height + rng.normal(size=size)
    points = rows[rng.integers(0, size, size=20)] + rng.normal(size=(20, width))
    folds = np.array(labels_of(KFold(count, shuffle=True, random_state=seed).split(rows), size))
    return rows, labels, targets, points, folds, count


@pytest.mark.parametrize("before", BEFORE)
def test_cross_validation_of_classifiers(before):
    requests, expected = [], []
    for seed in range(12):
        rows, labels, targets, points, folds, count = data(seed)
        for name, whole, others, model in CLASSIFIERS:
            requests.append(request(before, name, whole, others, rows.shape[1], count, folds, rows, points, labels, targets))
            if model is None:
                expected.append((name, count, None, None))
                continue
            theirs = make_pipeline(*BEFORE[before], model)
            scores = cross_val_score(theirs, rows, labels, cv=PredefinedSplit(folds), scoring="accuracy")
            expected.append((name, count, scores, theirs.fit(rows, labels).predict(points)))
    for line, (name, count, scores, answers) in zip(run(requests), expected):
        words = line.split()
        if scores is None:
            assert len(words) == count + 20 and "none" not in words
        else:
            assert [of_word(word) for word in words[:count]] == list(scores), name
            assert [int(word) for word in words[count:]] == list(answers), name


@pytest.mark.parametrize("before", BEFORE)
def test_cross_validation_of_regressors(before):
    requests, expected = [], []
    for seed in range(12):
        rows, labels, targets, points, folds, count = data(seed)
        for name, whole, others, model, scoring in REGRESSORS:
            requests.append(request(before, name, whole, others, rows.shape[1], count, folds, rows, points, labels, targets))
            theirs = make_pipeline(*BEFORE[before], model)
            scores = cross_val_score(theirs, rows, targets, cv=PredefinedSplit(folds), scoring=scoring)
            sign = -1 if scoring.startswith("neg_") else 1
            expected.append(np.concatenate([sign * scores, theirs.fit(rows, targets).predict(points)]))
    for line, want in zip(run(requests), expected):
        close(floats(line), want, rtol=1e-8, atol=1e-9)


def test_cross_validation_of_trees():
    """scikit-learn breaks ties between equally good cuts at random. With one deep cut on clean data there are none."""
    requests, expected = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        rows = rng.normal(size=(90, 3))
        labels = (rows[:, seed % 3] > 0.3).astype(int)
        points, folds = rng.normal(size=(20, 3)), np.arange(90) % 5
        requests.append(request("plain", "tree", [2, 1], [], 3, 5, folds, rows, points, labels, labels))
        theirs = DecisionTreeClassifier(max_depth=1)
        expected.append((cross_val_score(theirs, rows, labels, cv=PredefinedSplit(folds)), theirs.fit(rows, labels).predict(points)))
    for line, (scores, answers) in zip(run(requests), expected):
        assert [of_word(word) for word in line.split()[:5]] == list(scores)
        assert numbers(" ".join(line.split()[5:])) == list(answers)


def test_a_fold_with_no_good_model_has_no_score():
    """A NaN spoils each fit that learns from its row, so only the fold that holds it out has a model."""
    rows, labels, targets, points, folds, count = data(1)
    rows[7, 0] = np.nan
    for name, whole, others in (("ridge", [1], [0.5, 1e-9]), ("logistic", [30], [1.0, 1e-9])):
        [line] = run([request("plain", name, whole, others, rows.shape[1], count, folds, rows, points, labels, targets)])
        words = line.split()
        assert [word == "none" for word in words[:count]] == [fold != folds[7] for fold in range(count)]
        assert words[count:] == ["none"]


def test_what_a_fold_holds_does_not_reach_its_model():
    """The proof says so. Here a model that would copy a held-out target gets no credit for it."""
    rng = np.random.default_rng(8)
    rows, targets, folds = rng.normal(size=(60, 2)), rng.normal(size=60), np.arange(60) % 4
    [line] = run([request("plain", "neighbors-mean", [1, 1], [], 2, 4, folds, rows, rows, [], targets)])
    values = floats(line)
    assert np.array_equal(values[4:], targets)  # A model of all rows knows each target.
    assert np.all(values[:4] < 0.5)


def test_kmeans_from_random_samples():
    requests, expected = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        rows = rng.normal(size=(int(rng.integers(30, 200)), 3)) + 6 * rng.integers(0, 3, size=(1, 3))
        first = rows[np.random.RandomState(seed).permutation(len(rows))[:3]]
        requests.append(f"random_kmeans 3 25 0 {seed} {1 + seed % 3} 3 {matrix(rows)}")
        expected.append((KMeans(3, init=first, n_init=1, max_iter=25, tol=0, algorithm="lloyd").fit(rows), rows))
    for line, (theirs, rows) in zip(run(requests), expected):
        words = line.split()
        close(floats(" ".join(words[:9])).reshape(3, 3), theirs.cluster_centers_)
        assert numbers(" ".join(words[9:])) == list(theirs.labels_)


def test_kmeans_with_more_clusters_than_samples():
    [line] = run([f"random_kmeans 5 3 0 1 1 2 {matrix([[0.0, 1.0], [5.0, 6.0]])}"])
    assert len(line.split()) == 2 * 2 + 2


def label_lists():
    rng = np.random.default_rng(12)
    yield 3, np.array([5, 5, 1, 1, 1, 5, 5, 1, 0, 0, 0])
    for _ in range(60):
        classes, count = int(rng.integers(1, 8)), int(rng.integers(2, 9))
        labels = np.concatenate([np.full(int(rng.integers(count, 60)), c) for c in rng.permutation(20)[:classes]])
        yield count, labels if rng.random() < 0.2 else rng.permutation(labels)


def test_stratified_folds():
    cases = list(label_lists())
    for (count, labels), line in zip(cases, run([f"strata {count} {counts(labels)}" for count, labels in cases])):
        folds = numbers(line)
        assert folds == labels_of(StratifiedKFold(count).split(labels, labels), len(labels))
        for label in np.unique(labels):
            shares = np.bincount(np.array(folds)[labels == label], minlength=count)
            assert shares.max() - shares.min() <= 1


@pytest.mark.parametrize("seed", [0, 7, 2**32 - 1])
def test_shuffled_stratified_folds(seed):
    cases = list(label_lists())
    for (count, labels), line in zip(cases, run([f"shuffled_strata {seed} {count} {counts(labels)}" for count, labels in cases])):
        random = np.random.RandomState(seed)
        split = StratifiedKFold(count, shuffle=True, random_state=random)
        assert numbers(line)[:-1] == labels_of(split.split(labels, labels), len(labels))
        assert numbers(line)[-1] == random._bit_generator.random_raw()


def test_stratified_folds_that_scikit_learn_refuses():
    """A class with fewer rows than there are folds is dealt out as far as it goes, and without folds there is none for a row."""
    lines = run(["strata 3 0", "strata 1 3 4 4 4", "strata 4 3 0 0 1", "strata 0 2 1 1"])
    assert [numbers(line) for line in lines] == [[], [0, 0, 0], [0, 1, 2], []]


def test_best_of_by_its_definition():
    rng, requests, expected = np.random.default_rng(5), [], []
    for _ in range(400):
        values = rng.integers(0, 5, size=rng.integers(0, 8)).astype(float)
        values[rng.random(len(values)) < 0.3] = np.nan
        is_loss = int(rng.integers(0, 2))
        requests.append(f"best_of {is_loss} {vector(values)}")
        good = np.flatnonzero(~np.isnan(values))
        expected.append(0 if len(good) == 0 else int(good[(np.argmin if is_loss else np.argmax)(values[good])]))
    assert [int(line) for line in run(requests)] == expected


def test_grid_search():
    requests, expected = [], []
    for seed in range(12):
        rows, labels, targets, points, _, _ = data(seed)
        folds = np.array(labels_of(StratifiedKFold(4).split(rows, labels), len(rows)))
        grids = [
            ("neighbors", [1, 3, 5, 9, 15], [], KNeighborsClassifier(algorithm="brute"), "n_neighbors", labels, "accuracy"),
            ("ridge", [], [0.01, 1.0, 10.0, 1000.0], Ridge(solver="cholesky"), "alpha", targets, "r2"),
            ("ridge-mse", [], [1000.0, 10.0, 1.0, 0.01], Ridge(solver="cholesky"), "alpha", targets, "neg_mean_squared_error"),
        ]
        for name, settings, others, model, key, truth, scoring in grids:
            requests.append(" ".join(["search", name, counts(settings), vector(others), str(rows.shape[1]), "4", counts(folds),
                                      matrix(rows), matrix(points), counts(labels), vector(targets)]))
            theirs = GridSearchCV(model, {key: settings or others}, scoring=scoring, cv=PredefinedSplit(folds)).fit(rows, truth)
            sign = -1 if scoring.startswith("neg_") else 1
            expected.append((name, theirs.best_index_, sign * theirs.cv_results_["mean_test_score"], theirs.predict(points)))
    for line, (name, best, means, answers) in zip(run(requests), expected):
        words = line.split()
        assert int(words[0]) == best
        close([of_word(word) for word in words[1:len(means) + 1]], means, rtol=1e-9, atol=1e-12)
        rest = words[len(means) + 1:]
        close([float(word) if name == "neighbors" else of_word(word) for word in rest], answers, rtol=1e-8, atol=1e-9)


def test_a_search_passes_over_candidates_that_fail():
    """More neighbors than rows is no model for scikit-learn. Here a NaN in the data spoils a fold, and so each ridge."""
    rows, labels, targets, points, folds, count = data(1)
    rows[7, 0] = np.nan
    [line] = run([" ".join(["search", "ridge", counts([]), vector([0.5, 1.0]), str(rows.shape[1]), str(count), counts(folds),
                            matrix(rows), matrix(points), counts(labels), vector(targets)])])
    words = line.split()
    assert words[0] == "0" and np.isnan(of_word(words[1])) and np.isnan(of_word(words[2])) and words[3:] == ["none"]
