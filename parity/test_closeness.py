"""Neighbours that count the more the nearer they are, against scikit-learn's with `weights="distance"`."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_digits, load_iris, load_wine
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from harness import close, counts, matrix, of_word, plain_distance, plain_dot, plain_sum, ragged, run, same_bits, vector, wild


def request(x, labels, targets, points, classes, k, threads=1, name="neighbors-close"):
    return f"{name} {threads} {classes} {k} {matrix(x)} {counts(labels)} {vector(targets)} {matrix(points)}"


def read(line, count, classes):
    """The class, the shares and the mean for each point."""
    words = np.array(line.split(), dtype=object).reshape(count, classes + 2)
    values = np.array([[of_word(word) for word in row] for row in words[:, 1:]])
    return words[:, 0].astype(int), values[:, :-1], values[:, -1]


def compare(line, x, labels, targets, points, classes, k, algorithm="kd_tree"):
    guess, shares, means = read(line, len(points), classes)
    theirs = KNeighborsClassifier(k, weights="distance", algorithm=algorithm).fit(x, labels)
    assert list(theirs.classes_) == list(range(classes))
    close(shares, theirs.predict_proba(points), rtol=1e-7, atol=1e-9)
    # Where two classes have the same share, a rounding error decides.
    best = np.sort(shares, axis=1)
    clear = best[:, -1] - best[:, -2] > 1e-9 if classes > 1 else np.ones(len(points), dtype=bool)
    np.testing.assert_array_equal(guess[clear], theirs.predict(points)[clear])
    close(means, KNeighborsRegressor(k, weights="distance", algorithm=algorithm).fit(x, targets).predict(points), rtol=1e-7, atol=1e-9)
    return clear.mean()


@pytest.mark.parametrize("algorithm", ["kd_tree", "auto"])
def test_against_scikit_learn(algorithm):
    rng = np.random.default_rng(70)
    cases = []
    for case in range(80):
        classes, width, height, k = int(rng.integers(1, 5)), int(rng.integers(1, 7)), int(rng.integers(12, 150)), int(rng.integers(1, 12))
        labels = rng.permutation(np.arange(height) % classes)
        x = rng.normal(size=(height, width)) + labels[:, None]
        cases.append((x, labels, rng.normal(size=height), rng.normal(size=(20, width)) + 1, classes, k))
    lines = run([request(*case, threads=1 + at % 4) for at, case in enumerate(cases)])
    assert np.mean([compare(line, *case, algorithm) for case, line in zip(cases, lines)]) > 0.99


def test_points_that_are_rows():
    """Only the rows at the same place count then, and all of them alike."""
    x = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0]])
    labels, targets = [1, 0, 1, 1, 0], [10.0, 1.0, 2.0, 6.0, 20.0]
    line = run([request(x, labels, targets, x, 2, 4)])[0]
    guess, shares, means = read(line, 5, 2)
    assert guess.tolist() == [1, 1, 1, 1, 0]
    close(shares, [[0, 1], [1 / 3, 2 / 3], [1 / 3, 2 / 3], [1 / 3, 2 / 3], [1, 0]])
    close(means, [10, 3, 3, 3, 20])
    rng = np.random.default_rng(71)
    cases = []
    for _ in range(40):
        x = rng.integers(0, 4, size=(60, 2)).astype(float)
        # Many rows are at the same distance, and then the choice of the nearest ones differs. With all rows there is no choice.
        cases.append((x, np.arange(60) % 3, rng.normal(size=60), rng.integers(0, 5, size=(20, 2)).astype(float), 3, 60))
    for case, line in zip(cases, run([request(*case) for case in cases])):
        compare(line, *case)


def test_a_trained_model_knows_its_own_rows():
    rng = np.random.default_rng(72)
    x, targets = rng.normal(size=(300, 3)), rng.normal(size=300)
    labels = rng.integers(0, 4, 300)
    guess, _, means = read(run([request(x, labels, targets, x, 4, 7)])[0], 300, 4)
    assert guess.tolist() == labels.tolist() and means.tolist() == targets.tolist()


def by_definition(x, labels, targets, point, classes, k):
    """What `closeness/specs/Lib.antt` says, step by step."""
    far = [plain_distance(row, point) for row in x]
    places = sorted(range(len(x)), key=lambda i: (far[i], i))[:k]
    gaps = [np.float64(far[place]) for place in places]
    weights = [float(gap == 0) for gap in gaps] if any(gap == 0 for gap in gaps) else [np.float64(1) / np.sqrt(gap) for gap in gaps]
    total = np.float64(plain_sum(weights))
    shares = [np.float64(plain_sum(weight for weight, place in zip(weights, places) if labels[place] == class_)) / total for class_ in range(classes)]
    return [*shares, np.float64(plain_dot(weights, [targets[place] for place in places])) / total], int(np.argmax(shares))


def test_the_definition_to_the_bit():
    rng = np.random.default_rng(73)
    cases = []
    for case in range(120):
        height, width, classes = int(rng.integers(1, 40)), int(rng.integers(1, 6)), int(rng.integers(1, 5))
        scale = 10.0 ** rng.integers(-100, 100)
        x, points = rng.normal(size=(height, width)) * scale, rng.normal(size=(6, width)) * scale
        if case % 3 == 0:
            x, points = rng.integers(0, 3, (height, width)).astype(float), rng.integers(0, 3, (6, width)).astype(float)
        cases.append((x, rng.integers(0, classes, height), rng.normal(size=height), points, classes, int(rng.integers(1, height + 1))))
    for (x, labels, targets, points, classes, k), line in zip(cases, run([request(*case) for case in cases])):
        guess, shares, means = read(line, 6, classes)
        for point, one, row, mean in zip(points, guess, shares, means):
            values, best = by_definition(x, labels, targets, point, classes, k)
            same_bits([*row, mean], values)
            assert one == best


def test_a_tree_and_threads_change_no_bit():
    rng = np.random.default_rng(74)
    x, points = rng.normal(size=(20_000, 3)), rng.normal(size=(2000, 3))
    labels, targets = rng.integers(0, 3, 20_000), rng.normal(size=20_000)
    lines = run([request(x, labels, targets, points, 3, 8, threads) for threads in (1, 2, 5)])
    assert len(set(lines)) == 1
    compare(lines[0], x, labels, targets, points, 3, 8)


@pytest.mark.parametrize("load", [load_iris, load_wine, load_digits])
def test_real_data(load):
    data = load()
    held = np.arange(len(data.data)) % 4 == 0
    classes = len(data.target_names)
    case = (data.data[~held], data.target[~held], data.data[~held][:, 0], data.data[held], classes, 5)
    line = run([request(*case)])[0]
    compare(line, *case)
    assert (read(line, held.sum(), classes)[0] == data.target[held]).mean() > 0.65


def test_real_numbers():
    x, y = load_diabetes(return_X_y=True)
    held = np.arange(len(x)) % 4 == 0
    case = (x[~held], np.zeros((~held).sum(), dtype=int), y[~held], x[held], 1, 15)
    compare(run([request(*case)])[0], *case)


def test_odd_input_survives():
    rng = np.random.default_rng(75)
    requests = []
    for _ in range(150):
        height, width = int(rng.integers(0, 12)), int(rng.integers(0, 5))
        x, points = (ragged(rng, wild(rng, size, width), width) for size in (height, 3))
        labels, targets = rng.integers(0, 5, int(rng.integers(0, 13))), rng.normal(size=int(rng.integers(0, 13)))
        requests.append(request(x, labels, targets, points, int(rng.integers(0, 4)), int(rng.integers(0, 15)), int(rng.integers(0, 4))))
    assert len(run(requests)) == len(requests)
