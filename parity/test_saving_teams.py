"""Votes, means, stacks and corrected classifiers as bytes: what is loaded answers the same to the bit, and damaged bytes give nothing."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris

from harness import counts, matrix, run, vector


def parts(line):
    before, after, checks = line.split(" | ")
    same, cut, damaged, wrong = (int(word) for word in checks.split())
    return before, after, same, cut, damaged, wrong


def check(line):
    before, after, same, cut, damaged, wrong = parts(line)
    assert len(before.split()) > 1
    assert before == after  # Each number is shown by its bits.
    assert (same, cut, damaged, wrong) == (1, 0, 0, 0)


@pytest.mark.parametrize("kind", ["pair", "list", "stacked", "sigmoid", "isotonic"])
@pytest.mark.parametrize("load", [load_breast_cancer, load_iris])
def test_classes(kind, load):
    x, y = load(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(x))[:150]
    x, y = x[order, :6], y[order]
    check(run([" ".join(["kept_classes", kind, str(len(set(y))), str(x.shape[1]), matrix(x[:110]), counts(y[:110]), matrix(x[110:])])])[0])


def test_numbers():
    x, y = load_diabetes(return_X_y=True)
    check(run([" ".join(["kept_numbers", str(x.shape[1]), matrix(x[:150]), vector(y[:150]), matrix(x[150:200])])])[0])


@pytest.mark.parametrize("goes_on", [0, 1])
def test_curves(goes_on):
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    truth = (x + rng.normal(size=60) > 0).astype(int)
    points = np.append(np.linspace(-4, 4, 33), np.nan)
    line = run([" ".join(["kept_curves", str(goes_on), vector(x), vector(x + rng.normal(size=60)), counts(truth), vector(points)])])[0]
    for one in line.split("#"):
        check(one)
