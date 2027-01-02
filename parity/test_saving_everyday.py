"""Everyday models as bytes: what is loaded answers the same to the bit, and damaged bytes give nothing."""

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_iris

from harness import counts, matrix, run, vector
from test_saving_teams import check

KINDS = ["directions", "class", "number", "categories", "centers", "kernels", "process", "ridge"]


@pytest.mark.parametrize("kind", KINDS)
def test_iris(kind):
    x, y = load_iris(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(x))
    x, y = x[order], y[order]
    check(run([f"judge-kept {kind} 3 4 {matrix(x[:100])} {counts(y[:100])} {vector(x[:100, 0] + y[:100])} {matrix(x[100:])}"])[0])


@pytest.mark.parametrize("kind", ["number", "kernels", "process", "ridge"])
def test_diabetes(kind):
    x, y = load_diabetes(return_X_y=True)
    check(run([f"judge-kept {kind} 2 10 {matrix(x[:60])} {counts(y[:60] > 100)} {vector(y[:60])} {matrix(x[60:90])}"])[0])
