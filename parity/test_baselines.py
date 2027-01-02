"""Models that don't look at the rows, against `sklearn.dummy`."""

import math

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from harness import SPECIAL, close, counts, floats, matrix, run, to_word, vector


def classes_request(strategy, labels, weights=(), classes=None, rows=None):
    classes = max(labels) + 1 if classes is None else classes
    rows = np.zeros((len(labels), 1)) if rows is None else rows
    return f"every-class {classes} 1 {strategy} {matrix(rows)} {counts(labels)} {vector(weights)} {matrix(np.zeros((3, 1)))}"


def numbers_request(strategy, targets, weights=(), rows=None):
    rows = np.zeros((len(targets), 1)) if rows is None else rows
    return f"every-number 1 {strategy} {matrix(rows)} {vector(targets)} {vector(weights)} {matrix(np.zeros((3, 1)))}"


def test_classes():
    rng = np.random.default_rng(1)
    requests, models = [], []
    for round in range(80):
        classes = int(rng.integers(1, 6))
        labels = rng.integers(0, classes, size=int(rng.integers(1, 30)))
        weights = rng.choice([0.0, 0.5, 1.0, 2.0, 0.1], size=len(labels)) if round % 2 else None
        if weights is not None and weights.sum() == 0:
            weights[0] = 1.0
        for strategy in ("most_frequent", "prior", "constant"):
            constant = int(rng.choice(labels)) if strategy == "constant" else None
            requests.append(classes_request(strategy + (f" {constant}" if strategy == "constant" else ""), labels, () if weights is None else weights))
            models.append((DummyClassifier(strategy=strategy, constant=constant).fit(np.zeros((len(labels), 1)), labels, weights), max(labels) + 1))
    for line, (model, classes) in zip(run(requests), models):
        found, chances = line.split(" | ")
        assert [int(word) for word in found.split()] == list(model.predict(np.zeros((3, 1))))
        expected = np.zeros((3, classes))
        expected[:, model.classes_] = model.predict_proba(np.zeros((3, 1)))  # scikit-learn doesn't know of absent classes.
        close(floats(chances).reshape(3, classes), expected, rtol=1e-14)


def test_random_guesses():
    """The very same draws as scikit-learn's, from the same seed."""
    rng = np.random.default_rng(2)
    requests, expected = [], []
    for _ in range(60):
        classes = int(rng.integers(1, 8))
        labels = rng.integers(0, classes, size=int(rng.integers(1, 40)))
        size, seed = int(rng.integers(0, 200)), int(rng.integers(0, 2**32))
        for strategy in ("uniform", "stratified"):
            requests.append(f"every-guess {strategy} {classes} {size} {seed} {counts(labels)}")
            expected.append(DummyClassifier(strategy=strategy, random_state=seed).fit(np.zeros((len(labels), 1)), labels).predict(np.zeros((size, 1))))
    for line, wanted in zip(run(requests), expected):
        assert [int(word) for word in line.split()] == list(wanted)


def test_no_classes():
    lines = [
        classes_request("prior", [], classes=2), classes_request("prior", [0, 2], classes=2), classes_request("constant 1", [0, 2]),
        classes_request("constant 7", [0, 2]), classes_request("prior", [0, 1], rows=np.zeros((3, 1))), classes_request("prior", [0, 1], [1.0]),
        classes_request("prior", [0, 1], [0.0, 0.0]), classes_request("prior", [0, 1], [2.0, -1.0]), classes_request("prior", [0, 1], [2.0, math.nan]),
        "every-guess uniform 3 5 0 0", "every-guess stratified 1 5 0 2 0 1",
    ]
    assert run(lines) == ["none"] * len(lines)
    with pytest.raises(ValueError):
        DummyClassifier(strategy="constant", constant=1).fit(np.zeros((2, 1)), [0, 2])


def test_numbers():
    rng = np.random.default_rng(3)
    requests, expected = [], []
    for round in range(150):
        size = int(rng.integers(1, 40))
        targets = rng.normal(size=size) * 10.0 ** rng.integers(-3, 4) if round % 3 else rng.integers(-3, 4, size=size).astype(float)
        weights = rng.choice([0.0, 0.5, 1.0, 2.0, 0.1], size=size) if round % 2 else None
        if weights is not None and weights.sum() == 0:
            weights[0] = 1.0
        share = float(rng.choice([0.0, 1.0, 0.5, 0.25, 0.29, 0.57, rng.random()]))
        for strategy, extra in (("mean", {}), ("median", {}), ("quantile", {"quantile": share}), ("constant", {"constant": 2.5})):
            word = {"quantile": f" {to_word(share)}", "constant": f" {to_word(2.5)}"}.get(strategy, "")
            requests.append(numbers_request(strategy + word, targets, () if weights is None else weights))
            expected.append(DummyRegressor(strategy=strategy, **extra).fit(np.zeros((size, 1)), targets, weights).predict(np.zeros((3, 1))))
    for line, wanted in zip(run(requests), expected):
        close(floats(line), wanted, rtol=1e-12, atol=1e-12)


def test_no_numbers():
    good = [1.0, 2.0]
    lines = [numbers_request(f"quantile {to_word(share)}", good) for share in (-0.1, 1.1, math.nan)]
    lines += [numbers_request("mean", []), numbers_request("mean", good, rows=np.zeros((3, 1))), numbers_request("median", good, [0.0, 0.0])]
    lines += [numbers_request(way, [1.0, bad]) for way in ("mean", "median") for bad in (math.nan, math.inf, -math.inf)]
    assert run(lines) == ["none"] * len(lines)
    wild = [x for x in SPECIAL if math.isfinite(x)]
    assert floats(run([numbers_request("median", wild)])[0])[0] == np.median(wild)
