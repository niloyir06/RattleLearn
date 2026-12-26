"""Which columns a model goes by, against `sklearn.inspection`. The random orders are the same ones."""

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, load_iris
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsClassifier

from harness import counts, matrix, of_word, run, vector


def floats(line):
    return np.array([of_word(word) for word in line.split()])


def drawn(seed):
    """The seed that scikit-learn draws for the columns from a `random_state`."""
    return int(np.random.RandomState(seed).randint(np.iinfo(np.int32).max + 1))


@pytest.mark.parametrize("name,scoring", [("ridge", "r2"), ("ridge-error", "neg_mean_squared_error")])
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_numbers(name, scoring, seed):
    rows, targets = load_diabetes(return_X_y=True)
    rows = rows * 20
    found = floats(run([f"importances {name} {rows.shape[1]} 6 {drawn(seed)} {matrix(rows)} {vector(targets)}"])[0])
    theirs = permutation_importance(Ridge(1.0).fit(rows, targets), rows, targets, scoring=scoring, n_repeats=6, random_state=seed)
    np.testing.assert_allclose(found.reshape(rows.shape[1], 6), theirs.importances, rtol=1e-7, atol=1e-9 * np.abs(theirs.importances).max())


@pytest.mark.parametrize("seed", [0, 3])
def test_classes(seed):
    rows, labels = load_iris(return_X_y=True)
    rows = rows + 1e-3 * np.random.default_rng(0).random(rows.shape)
    rows = np.hstack([rows, np.zeros((len(rows), 1))])
    found = floats(run([f"importances neighbors {rows.shape[1]} 5 {drawn(seed)} {matrix(rows)} {counts(labels)}"])[0]).reshape(-1, 5)
    theirs = permutation_importance(KNeighborsClassifier(5).fit(rows, labels), rows, labels, n_repeats=5, random_state=seed)
    np.testing.assert_allclose(found, theirs.importances, atol=1e-12)
    assert not found[-1].any()


def test_dependence():
    rows, targets = load_diabetes(return_X_y=True)
    rows = rows * 20
    model = Ridge(1.0).fit(rows, targets)
    for place in (0, 2, 9):
        theirs = partial_dependence(model, rows, [place], method="brute", kind="average", grid_resolution=15)
        ours = floats(run([f"dependence {rows.shape[1]} {place} {matrix(rows)} {vector(targets)} {vector(theirs['grid_values'][0])}"])[0])
        np.testing.assert_allclose(ours, theirs["average"][0], rtol=1e-8)


def test_a_column_that_is_not_there():
    rows, targets = np.arange(12.0).reshape(6, 2), np.arange(6.0)
    # The rows have two columns, so nothing depends on a third one.
    assert floats(run([f"importances ridge 3 4 5 {matrix(rows)} {vector(targets)}"])[0])[8:].tolist() == [0.0] * 4
