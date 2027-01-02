"""Reports about classifiers, against `classification_report`, and the texts of numbers, against Python's."""

import math

import numpy as np
import pytest
from sklearn.datasets import load_digits, load_wine
from sklearn.metrics import classification_report
from sklearn.naive_bayes import GaussianNB

from harness import close, counts, floats, run, vector


def texts(names):
    return " ".join([str(len(names)), *("x" + name.encode().hex() for name in names)])


def request(truth, guess, classes, places=2, weights=(), names=()):
    return f"judge-report {classes} {places} {counts(truth)} {counts(guess)} {vector(weights)} {texts(names)}"


def numbers(truth, guess, classes, weights=None):
    """All numbers of scikit-learn's report, in the order of ours."""
    it = classification_report(truth, guess, labels=range(classes), sample_weight=weights, output_dict=True, zero_division=0)
    heads = ["precision", "recall", "f1-score"]
    rates = [it[str(one)][head] for head in [*heads, "support"] for one in range(classes)]
    return rates + [it[mean][head] for mean in ("macro avg", "weighted avg") for head in heads] + [it["accuracy"], it["macro avg"]["support"]]


def same_text(line, expected):
    assert line.replace("$", "\n") == expected


def split(line):
    first, text = line.split(" | ", 1)
    return floats(first), text


def test_random():
    rng = np.random.default_rng(1)
    requests, wanted = [], []
    for round in range(150):
        classes, size, places = int(rng.integers(1, 13)), int(rng.integers(1, 200)), int(rng.integers(0, 23))
        truth, guess = rng.integers(0, classes, size=size), rng.integers(0, classes, size=size)
        if round % 3:
            guess = np.where(rng.random(size) < 0.8, truth, guess)
        names = ["class " + "é" * int(rng.integers(0, 20)) for _ in range(classes)] if round % 2 else []
        requests.append(request(truth, guess, classes, places, names=names))
        text = classification_report(truth, guess, labels=range(classes), target_names=names or None, digits=places, zero_division=0)
        wanted.append((numbers(truth, guess, classes), text))
    for line, (rates, text) in zip(run(requests), wanted):
        ours, mine = split(line)
        close(ours, rates, rtol=1e-14)
        # The last digits of the rates differ now and then, and so may a text with many digits.
        head = [part.split(".")[0] for part in text.split()]
        assert [part.split(".")[0] for part in mine.replace("$", "\n").split()] == head
        if max((len(part.split(".")[1]) for part in text.split() if "." in part), default=0) <= 12:
            same_text(mine, text)


@pytest.mark.parametrize("load", [load_wine, load_digits])
def test_real_data(load):
    x, y = load(return_X_y=True)
    guess = GaussianNB().fit(x[::2], y[::2]).predict(x)
    classes = int(y.max()) + 1
    names = [f"kind {one}" for one in range(classes)]
    [plain, named, whole] = run([request(y, guess, classes), request(y, guess, classes, 4, names=names), request(y, guess, classes, 0)])
    close(split(plain)[0], numbers(y, guess, classes), rtol=1e-14)
    same_text(split(plain)[1], classification_report(y, guess))
    same_text(split(named)[1], classification_report(y, guess, target_names=names, digits=4))
    same_text(split(whole)[1], classification_report(y, guess, digits=0))


def test_weights():
    rng = np.random.default_rng(2)
    requests, wanted = [], []
    for round in range(80):
        classes, size = int(rng.integers(1, 7)), int(rng.integers(1, 80))
        truth, guess = rng.integers(0, classes, size=size), rng.integers(0, classes, size=size)
        weights = rng.choice([0.0, 0.5, 1.0, 2.0], size=size) if round % 2 else rng.random(size) * 3
        weights[0] = 1.0
        requests.append(request(truth, guess, classes, 3, weights))
        wanted.append(numbers(truth, guess, classes, weights))
    for line, rates in zip(run(requests), wanted):
        close(split(line)[0], rates, rtol=1e-12, atol=1e-13)
    # A weight of 2 is as good as a second row, also in the text.
    truth, guess = [0, 1, 1, 2], [0, 1, 2, 2]
    [heavy, twice, half] = run([request(truth, guess, 3, 2, [2, 1, 1, 1]), request([0, *truth], [0, *guess], 3), request(truth, guess, 3, 2, [0.5, 1, 1, 1])])
    assert heavy == twice
    assert half.replace("$", "\n").split("\n")[2].split() == ["0", "1.00", "1.00", "1.00", "0.50"]


def test_bad_input():
    lines = [request([], [], 2), request([0], [0], 0), request([0, 1], [0], 2), request([0, 2], [0, 1], 2), request([0, 1], [0, 2], 2),
             request([0, 1], [0, 1], 2, 2, [1.0]), request([0, 1], [0, 1], 2, 2, [0.0, 0.0]), request([0, 1], [0, 1], 2, 2, [1.0, -1.0]),
             request([0, 1], [0, 1], 2, 2, [1.0, math.nan]), request([0, 1], [0, 1], 2, 2, [1.0, math.inf])]
    assert run(lines) == ["none"] * len(lines)
    # More digits than 22 aren't written, and more names than classes don't matter.
    [many, most] = run([request([0], [0], 1, 10**15, names=["a", "b" * 30]), request([0], [0], 1, 22, names=["a"])])
    assert many == most


def test_decimals():
    rng = np.random.default_rng(3)
    values = [0.0, 0.5, 1.5, 2.5, 0.125, 0.375, 1e-300, 5e-324, 1.0, 0.1, 0.05, 0.15, 0.25, 0.35, 0.995, 1.005, 2.675, 123456789.125, 2.0**52,
              2.0**53, 2.0**53 + 2, 2.0**100, 2.0**126, 1.5 * 2.0**126, 4503599627370495.5, 1 / 3, 2 / 3, 0.9999999, 2.0**-60, 2.0**-128]
    values += list(rng.random(300)) + list(10.0 ** rng.uniform(-20, 30, size=300)) + list(rng.integers(0, 4000, size=300) / 32)
    for places in [0, 1, 2, 3, 5, 8, 17, 22]:
        [line] = run([f"judge-decimal {places} {vector(values)}"])
        assert line.split() == [f"{value:.{places}f}" for value in values]
    [line] = run([f"judge-decimal 2 {vector([math.nan, -math.nan, math.inf, 2.0**127, -1.25, -0.0])}"])
    assert line.split() == ["nan", "nan", "huge", "huge", "1.25", "0.00"]
