"""Discriminant analysis, against scikit-learn's `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis`."""

import warnings

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

from harness import close, counts, floats, matrix, ragged, run, to_word, wild

DATA = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


def request(kind, rows, labels, points=None, classes=None, shrinkage=0.0, tolerance=1e-4, count=None, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    classes = max(labels) + 1 if classes is None else classes
    count = "" if kind != "directions" else f"{classes if count is None else count} "
    return (f"every-{kind} {classes} {count}{to_word(shrinkage)} {to_word(tolerance)} {threads} {width} {matrix(rows)} {counts(labels)} "
            f"{matrix(rows if points is None else points)}")


def parted(line, classes):
    """The classes and the chances."""
    if line == "none":
        return None
    first, second = line.split(" | ")
    return np.array([int(word) for word in first.split()]), floats(second).reshape(-1, classes)


def check(line, model, points, rtol=1e-7):
    found, chances = parted(line, len(model.classes_))
    expected = model.predict_proba(points)
    close(chances, expected, rtol=rtol, atol=1e-9)
    top = np.sort(expected, axis=1)
    clear = np.ones(len(points), bool) if top.shape[1] < 2 else top[:, -1] - top[:, -2] > 1e-6
    assert (found == model.classes_.searchsorted(model.predict(points)))[clear].all()


def table(rng, rows, width, classes, spread=1.0):
    labels = np.concatenate([np.arange(classes), np.arange(classes), rng.integers(0, classes, size=rows - 2 * classes)])
    turn = rng.normal(size=(width, width))
    return rng.normal(size=(rows, width)) @ turn + spread * rng.normal(size=(classes, width))[labels] + 5 * rng.normal(size=width), labels


@pytest.mark.parametrize("name", DATA)
def test_linear_on_real_data(name):
    data = DATA[name]()
    rows, labels = data.data, data.target
    lines = run([request("linear", rows, labels), request("linear", rows, labels, shrinkage=0.3)])
    check(lines[0], LinearDiscriminantAnalysis().fit(rows, labels), rows, 1e-6)
    check(lines[1], LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.3).fit(rows, labels), rows, 1e-6)


def test_linear_on_random_data():
    rng = np.random.default_rng(1)
    requests, models = [], []
    for _ in range(60):
        classes, width = int(rng.integers(2, 6)), int(rng.integers(1, 9))
        rows, labels = table(rng, int(rng.integers(30, 120)), width, classes)
        shrinkage = float(rng.choice([0.0, 0.0, 0.1, 0.7, 1.0]))
        points = rows[:20] + rng.normal(size=(20, width))
        model = LinearDiscriminantAnalysis(solver="svd" if shrinkage == 0 else "lsqr", shrinkage=None if shrinkage == 0 else shrinkage)
        requests.append(request("linear", rows, labels, points, shrinkage=shrinkage))
        models.append((model.fit(rows, labels), points))
    for line, (model, points) in zip(run(requests), models):
        check(line, model, points)


def test_columns_that_depend_on_others():
    """The default solver leaves out the directions in which no class varies."""
    rng = np.random.default_rng(2)
    rows, labels = table(rng, 90, 4, 3)
    flat = np.column_stack([rows, rows[:, 0] + rows[:, 1], np.full(90, 7.25), rows[:, 2] * 1000])
    few, few_labels = table(rng, 12, 20, 3)
    apart = np.column_stack([rows, labels * 1.0])  # A column that is constant within each class doesn't count.
    lines = run([request("linear", flat, labels), request("linear", few, few_labels), request("linear", apart, labels)])
    check(lines[0], LinearDiscriminantAnalysis().fit(flat, labels), flat, 1e-6)
    check(lines[1], LinearDiscriminantAnalysis().fit(few, few_labels), few, 1e-6)
    check(lines[2], LinearDiscriminantAnalysis().fit(apart, labels), apart, 1e-6)
    # 0.1 has no exact mean, so scikit-learn takes the rounding of this column for something that varies.
    tenth = np.column_stack([rows, np.full(90, 0.1)])
    check(run([request("linear", tenth, labels)])[0], LinearDiscriminantAnalysis().fit(rows, labels), rows)


@pytest.mark.parametrize("scale", [1e-100, 1e-5, 1e5, 1e100])
def test_scales(scale):
    rows, labels = load_wine(return_X_y=True)
    line, directions = run([request("linear", rows * scale, labels), request("directions", rows * scale, labels)])
    check(line, LinearDiscriminantAnalysis().fit(rows, labels), rows, 1e-6)
    compare_directions(directions, LinearDiscriminantAnalysis().fit(rows, labels), rows, rows, 1e-6)


def compare_directions(line, model, rows, points, rtol=1e-7):
    parts, first, later = (floats(part) for part in line.split(" | "))
    count = len(parts)
    expected = model.transform(points)
    assert count == expected.shape[1]
    close(parts, model.explained_variance_ratio_[:count], rtol=rtol, atol=1e-9)
    first, later = first.reshape(len(rows), count), later.reshape(len(points), count)
    signs = np.sign((later * expected).sum(axis=0))
    close(later * signs, expected, rtol=rtol, atol=1e-6)
    if points is rows:
        assert (first == later).all()


@pytest.mark.parametrize("name", DATA)
def test_directions_on_real_data(name):
    rows, labels = DATA[name](return_X_y=True)
    model = LinearDiscriminantAnalysis().fit(rows, labels)
    few = LinearDiscriminantAnalysis(n_components=1).fit(rows, labels)
    lines = run([request("directions", rows, labels), request("directions", rows, labels, count=1)])
    compare_directions(lines[0], model, rows, rows, 1e-6)
    compare_directions(lines[1], few, rows, rows, 1e-6)


def test_directions_with_shrinkage():
    """scikit-learn doesn't center here, and it shrinks the covariance of all rows too, which changes only the lengths."""
    rng = np.random.default_rng(3)
    rows, labels = table(rng, 80, 5, 4)
    line = run([request("directions", rows, labels, shrinkage=0.4)])[0]
    parts, first, _ = (floats(part) for part in line.split(" | "))
    within = sum(np.cov(rows[labels == k].T, bias=True) * (labels == k).mean() for k in range(4))
    shrunk = 0.6 * within + 0.4 * np.trace(within) / 5 * np.eye(5)
    first = first.reshape(80, 3)
    weights = np.linalg.lstsq(np.column_stack([rows, np.ones(80)]), first, rcond=None)[0][:5]
    close(weights.T @ shrunk @ weights, np.eye(3), atol=1e-8)
    means = np.array([first[labels == k].mean(axis=0) for k in range(4)])
    between = (means * (np.bincount(labels) / 80)[:, None]).T @ means
    close(between, np.diag(np.diag(between)), atol=1e-8)
    close(np.diag(between) / np.trace(between), parts, rtol=1e-8)


def test_equal_centers():
    rows = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] * 2)
    labels = [0] * 4 + [1] * 4
    lines = run([request("directions", rows, labels), request("linear", rows, labels)])
    assert [part.strip() for part in lines[0].split("|")] == ["", "", ""]
    assert LinearDiscriminantAnalysis().fit(rows, labels).transform(rows).shape == (8, 0)
    close(parted(lines[1], 2)[1], np.full((8, 2), 0.5))


@pytest.mark.parametrize("name", ["iris", "wine", "digits"])
def test_quadratic_on_real_data(name):
    rows, labels = DATA[name](return_X_y=True)
    shrinkage = 0.1 if name == "digits" else 0.0
    line = run([request("quadratic", rows, labels, shrinkage=shrinkage)])[0]
    check(line, QuadraticDiscriminantAnalysis(reg_param=shrinkage).fit(rows, labels), rows, 1e-6)


def test_quadratic_on_random_data():
    rng = np.random.default_rng(4)
    requests, models = [], []
    for _ in range(60):
        classes, width = int(rng.integers(2, 6)), int(rng.integers(1, 9))
        rows, labels = table(rng, int(rng.integers(150, 250)), width, classes)
        shrinkage = float(rng.choice([0.0, 0.0, 0.1, 0.7, 1.0]))
        points = rows[:20] + rng.normal(size=(20, width))
        requests.append(request("quadratic", rows, labels, points, shrinkage=shrinkage))
        try:
            models.append((QuadraticDiscriminantAnalysis(reg_param=shrinkage).fit(rows, labels), points))
        except np.linalg.LinAlgError:
            models.append((None, points))
    for line, (model, points) in zip(run(requests), models):
        if model is None:
            assert line == "none"
        else:
            check(line, model, points)


def test_quadratic_refuses_what_scikit_learn_refuses():
    """The tolerance is absolute, as in scikit-learn 1.9. So the breast cancer data needs a smaller one."""
    rows, labels = load_breast_cancer(return_X_y=True)
    with pytest.raises(np.linalg.LinAlgError):
        QuadraticDiscriminantAnalysis().fit(rows, labels)
    lines = run([request("quadratic", rows, labels), request("quadratic", rows, labels, tolerance=1e-12)])
    assert lines[0] == "none"
    check(lines[1], QuadraticDiscriminantAnalysis(tol=1e-12).fit(rows, labels), rows, 1e-5)
    flat = np.column_stack([rows[:, :2], rows[:, 0] - rows[:, 1]])
    with pytest.raises(np.linalg.LinAlgError):
        QuadraticDiscriminantAnalysis().fit(flat, labels)
    assert run([request("quadratic", flat, labels)]) == ["none"]
    # Around the border: the least variance is 0.25 in one class.
    edge = np.array([[0.0], [1.0], [0.0], [1.0], [0.0], [4.0], [0.0], [4.0]])
    lines = run([request("quadratic", edge, [0] * 4 + [1] * 4, tolerance=tolerance) for tolerance in (0.25, 0.24)])
    assert lines[0] == "none" and lines[1] != "none"


def test_quadratic_with_few_rows():
    """scikit-learn needs more rows than columns in each class. Here `reg_param` is enough."""
    rng = np.random.default_rng(5)
    rows, labels = rng.normal(size=(7, 5)), np.array([0, 0, 0, 1, 1, 1, 2])
    with pytest.raises(ValueError):
        QuadraticDiscriminantAnalysis(reg_param=0.3).fit(rows, labels)
    found, chances = parted(run([request("quadratic", rows, labels, shrinkage=0.3)])[0], 3)
    logs = np.empty((7, 3))
    for k in range(3):
        own = rows[labels == k]
        covariance = 0.7 * np.cov(own.T, bias=True) + 0.3 * np.eye(5)
        logs[:, k] = multivariate_normal(own.mean(axis=0), covariance).logpdf(rows) + np.log(len(own) / 7)
    expected = np.exp(logs - logs.max(axis=1, keepdims=True))
    close(chances, expected / expected.sum(axis=1, keepdims=True), rtol=1e-8)
    assert (found == logs.argmax(axis=1)).all()


@pytest.mark.parametrize("kind", ["linear", "quadratic"])
def test_absent_classes(kind):
    """A class without rows is never the answer. scikit-learn doesn't know of it."""
    rows, labels = load_iris(return_X_y=True)
    model = (LinearDiscriminantAnalysis() if kind == "linear" else QuadraticDiscriminantAnalysis()).fit(rows, labels)
    found, chances = parted(run([request(kind, rows, labels * 2 + 1, classes=7)])[0], 7)
    assert (chances[:, [0, 2, 4, 6]] == 0).all()
    close(chances[:, [1, 3, 5]], model.predict_proba(rows), rtol=1e-7, atol=1e-9)
    assert (found == model.predict(rows) * 2 + 1).all()
    line = run([request("directions", rows, labels * 2 + 1, classes=7)])[0]
    compare_directions(line, LinearDiscriminantAnalysis().fit(rows, labels), rows, rows, 1e-6)


def test_one_class():
    rows = np.random.default_rng(6).normal(size=(9, 2))
    for line in run([request("linear", rows, [0] * 9), request("quadratic", rows, [0] * 9)]):
        found, chances = parted(line, 1)
        assert (found == 0).all() and (chances == 1).all()


def test_no_model():
    rows = np.random.default_rng(7).normal(size=(8, 2))
    labels = [0, 1] * 4
    nothing = np.zeros((0, 2))
    bad = rows.copy()
    bad[3, 1] = np.nan
    endless = rows.copy()
    endless[3, 1] = np.inf
    huge = rows * 1e200
    lines = []
    for kind in ("linear", "directions", "quadratic"):
        lines += [
            request(kind, nothing, [], rows, classes=2, width=2), request(kind, rows, labels[:7], classes=2), request(kind, rows, labels, classes=1),
            request(kind, bad, labels, rows), request(kind, endless, labels, rows), request(kind, huge, labels, rows),
            # No row differs from the center of its class.
            request(kind, np.array([[1.0, 2.0], [3.0, 4.0]] * 4), labels),
        ]
    assert run(lines) == ["none"] * len(lines)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception):
            LinearDiscriminantAnalysis().fit(np.array([[1.0, 2.0], [3.0, 4.0]] * 4), labels).predict(rows)


def test_malformed():
    """Anything goes in, and the answer doesn't depend on the threads."""
    rng = np.random.default_rng(8)
    requests = []
    for _ in range(150):
        width = int(rng.integers(0, 5))
        height = int(rng.integers(0, 12))
        rows, points = ragged(rng, wild(rng, height, width), width), ragged(rng, wild(rng, 4, width), width)
        labels = rng.integers(0, 4, size=max(0, height + int(rng.integers(-1, 2)) * int(rng.random() < 0.2)))
        classes = int(rng.integers(3, 5))
        for kind in ("linear", "directions", "quadratic"):
            for threads in (1, 3):
                requests.append(request(kind, rows, labels, points, classes=classes, tolerance=0.0, shrinkage=0.5, threads=threads, width=width))
    lines = run(requests)
    assert lines[::2] == lines[1::2]
