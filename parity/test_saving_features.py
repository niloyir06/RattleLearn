"""Chosen and changed columns, mixtures, outliers and other lines as bytes: what is loaded answers the same to the bit, has the same
bytes when it is saved again, and damaged bytes give nothing."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris

from harness import counts, matrix, run, to_word, vector
from test_saving_teams import check

KINDS = ["chosen", "ranks", "normal-ranks", "bins", "marks", "powers", "near-fill", "encoded", "guided", "full", "diagonal",
         "isolated", "local", "poisson", "huber", "quantile", "directions"]


def request(kind, x, y, targets, points):
    return " ".join(["kept-feature", kind, str(len(set(y))), str(x.shape[1]), matrix(x), counts(y), vector(targets), matrix(points)])


@pytest.mark.parametrize("load", [load_iris, load_breast_cancer])
@pytest.mark.parametrize("kind", KINDS)
def test_all_kinds(load, kind):
    x, y = load(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(x))[:150]
    x, y = x[order, :5], y[order]
    targets = np.abs(x[:, 0] + np.random.default_rng(1).normal(size=150))
    points = x[120:]
    if kind in ("encoded", "marks"):
        x, points = np.round(x), np.round(points)
    if kind in ("near-fill", "bins", "ranks", "powers"):
        x, points = (np.where(np.random.default_rng(2).random(z.shape) < 0.1, np.nan, z) for z in (x, points))
    check(run([request(kind, x[:120], y[:120], targets[:120], points)])[0])


def test_each_kind_has_its_own_number():
    wrong, *marks = map(int, run([f"feature-kinds {vector([1.0, 2.0])} {to_word(3.0)}"])[0].split())
    assert wrong == 0 and len(set(marks)) == len(marks) == 20 and all(100 <= mark < 140 for mark in marks)
