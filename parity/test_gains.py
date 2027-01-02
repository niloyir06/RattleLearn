"""How much the columns help the trees of a model, against its definition and against `feature_importances_`."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

import histogram as plain
from harness import SPECIAL, close, counts, matrix, of_word, run, to_word, vector
from test_forest import tree_of, weights_for

LABELED = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


def request(kind, plan, rows, labels, targets, weights, classes, threads=2, width=None):
    names = {"t": "depth least split tries alpha seed", "f": "trees depth least tries bins seed bootstrap", "e": "trees depth least split tries seed bootstrap"}
    plan = dict(dict(trees=3, depth=30, least=1, split=2, tries=99, bins=255, seed=0, bootstrap=0, alpha=0.0), **plan)
    settings = " ".join(to_word(plan[name]) if name == "alpha" else str(int(plan[name])) for name in names[kind[0]].split())
    width = len(rows[0]) if width is None else width
    return f"gains {kind} {classes} {threads} {width} {matrix(rows)} {counts(labels)} {vector(targets)} {vector(weights)} {settings}"


def parts(line, width, slots, trees):
    words = iter(line.split())
    found = np.array([of_word(next(words)) for _ in range(width)])
    grown = [tree_of(words, slots) for _ in range(trees)]
    assert next(words, None) is None
    return found, grown


def first(line, count):
    return np.array([of_word(word) for word in line.split()[:count]])


def spread(places, slots, weights, targets):
    """What the rows weigh times their impurity, straight from its definition."""
    w = weights[places]
    if not w.sum() > 0:
        return 0.0
    if slots > 1 or targets.dtype == int:
        shares = np.array([w[targets[places] == k].sum() for k in range(slots)]) / w.sum()
        return w.sum() * (1 - (shares**2).sum())
    middle = (w * targets[places]).sum() / w.sum()
    return (w * (targets[places] - middle) ** 2).sum()


def shares(xs):
    return xs / xs.sum() if xs.sum() > 0 else np.zeros(len(xs))


def by_definition(tree, rows, slots, weights, targets):
    out = np.zeros(rows.shape[1])

    def visit(node, places):
        if isinstance(node, tuple):
            low = rows[places, node[0]] <= node[1]
            sides = places[low], places[~low]
            before, after = spread(places, slots, weights, targets), sum(spread(side, slots, weights, targets) for side in sides)
            out[node[0]] += before - after
            visit(node[2], sides[0])
            visit(node[3], sides[1])
    visit(tree, np.arange(len(rows)))
    return shares(out)


@pytest.mark.parametrize("kind", ["tree", "tree-mean", "forest", "forest-mean", "extra", "extra-mean"])
def test_by_its_definition(kind):
    rng, requests, expected = np.random.default_rng(len(kind)), [], []
    for index in range(60):
        size, width, classes = int(rng.integers(1, 60)), int(rng.integers(1, 6)), int(rng.integers(1, 5))
        rows = rng.normal(size=(size, width)) if index % 2 else rng.integers(0, 6, size=(size, width)) / 2.0
        labels, targets = rng.integers(0, classes, size), rng.normal(size=size) * 10.0 ** rng.integers(-3, 4) + rows[:, 0]
        weights = np.array(weights_for(rng, size)) if index % 3 == 0 else np.ones(size)
        plan = dict(trees=1 if kind[0] == "t" else 4, depth=int(rng.integers(0, 7)), tries=int(rng.integers(1, 6)), seed=index, bootstrap=index % 4 > 1)
        requests.append(request(kind, plan, rows, labels, targets, weights, classes, 1 + index % 3))
        expected.append((plan, rows, targets if "mean" in kind else labels, weights, 1 if "mean" in kind else classes))
    for line, (plan, rows, answers, weights, slots) in zip(run(requests), expected):
        found, trees = parts(line, rows.shape[1], slots, plan["trees"])
        each = []
        for i, tree in enumerate(trees):
            own = weights if kind[0] == "t" else plain.tree_weights(weights, plan, i)
            each.append(by_definition(tree, rows, slots, own, answers))
        close(found, shares(np.sum(each, axis=0)), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("kind", ["forest", "forest-mean", "extra", "extra-mean"])
def test_gains_that_are_kept_while_the_forest_grows(kind):
    """The model is the same (the program checks it), and the shares only differ by rounding."""
    rng, plain_ones, kept = np.random.default_rng(len(kind)), [], []
    for index in range(80):
        size, width, classes = int(rng.integers(1, 200)), int(rng.integers(1, 6)), int(rng.integers(1, 5))
        rows = rng.normal(size=(size, width)) if index % 2 else rng.integers(0, 6, size=(size, width)) / 2.0
        labels, targets = rng.integers(0, classes, size), rng.normal(size=size) * 10.0 ** rng.integers(-3, 4) + rows[:, 0]
        weights = np.array(weights_for(rng, size)) if index % 3 == 0 else np.ones(size)
        plan = dict(trees=4, depth=int(rng.integers(0, 9)), least=int(rng.integers(1, 4)), tries=int(rng.integers(1, 6)), seed=index, bootstrap=index % 4 > 1)
        for name, requests in ((kind, plain_ones), (kind + "-kept", kept)):
            for threads in (1, 4):
                requests.append(request(name, plan, rows, labels, targets, weights, classes, threads))
    for later, learned, asked in zip(run(plain_ones), run(kept), kept):
        width = int(asked.split()[4])
        assert later.split()[width:] == learned.split()[width:]
        close(first(learned, width), first(later, width), rtol=1e-6, atol=1e-7)


def test_kept_gains_of_real_data():
    for name, way in ((name, way) for name in LABELED for way in ("forest", "extra")):
        rows, labels = LABELED[name](return_X_y=True)
        plan = dict(trees=20, tries=3, bootstrap=1)
        lines = run([request(kind, plan, rows, labels, [], np.ones(len(rows)), labels.max() + 1, 4) for kind in (way, way + "-kept")])
        width = rows.shape[1]
        close(first(lines[1], width), first(lines[0], width), rtol=1e-9, atol=1e-12)
    rows, targets = load_diabetes(return_X_y=True)
    lines = run([request(kind, dict(trees=20, bootstrap=1), rows, [], targets, np.ones(len(rows)), 1, 4) for kind in ("forest-mean", "forest-mean-kept")])
    close(first(lines[1], 10), first(lines[0], 10), rtol=1e-6, atol=1e-9)


def test_kept_gains_of_hard_input():
    """A weight that can't be used gives no model, and a table with holes and wild numbers gives shares."""
    rows = np.arange(6.0).reshape(3, 2)
    for kind in ("forest-kept", "forest-mean-kept", "extra-kept", "extra-mean-kept"):
        for bad in (-1.0, np.nan, np.inf):
            assert run([request(kind, {}, rows, [0, 1, 1], [0.0, 1.0, 2.0], [1.0, bad, 1.0], 2)]) == ["none"]
        assert run([request(kind, {}, rows, [0, 1, 1], [0.0, 1.0, 2.0], [1.0, 1.0], 2)]) == ["none"]
    rng = np.random.default_rng(4)
    for seed in range(30):
        rows, labels = rng.choice(SPECIAL, size=(20, 3)), rng.integers(0, 3, 20)
        for way in ("forest", "extra"):
            lines = run([request(kind, dict(seed=seed, tries=2, bootstrap=1), rows, labels, [], np.ones(20), 3) for kind in (way, way + "-kept")])
            close(first(lines[1], 3), first(lines[0], 3), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("depth", [1, 3, 30])
def test_whole_trees_against_scikit_learn(depth):
    """Without ties between cuts, the trees are the same, and so are the shares. Two rows can be parted by any column, so
    small leaves would bring ties."""
    for seed in range(6):
        rng = np.random.default_rng([depth, seed])
        rows = rng.normal(size=(200, 5))
        targets, weights = rows[:, 1] * 2 + rows[:, 3] ** 2 + rng.normal(size=200) / 5, rng.random(200) + 0.1
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=10, random_state=0).fit(rows, targets, sample_weight=weights)
        found, _ = parts(run([request("tree-mean", dict(depth=depth, least=10, trees=1), rows, [], targets, weights, 1)])[0], 5, 1, 1)
        close(found, tree.feature_importances_, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", LABELED)
def test_forests_on_real_data(name):
    """The trees draw other features than scikit-learn's, so the shares are only alike."""
    rows, labels = LABELED[name](return_X_y=True)
    classes, width, ones = labels.max() + 1, rows.shape[1], np.ones(len(rows))
    tries = int(np.sqrt(width))
    for kind, model in (("forest", RandomForestClassifier), ("extra", ExtraTreesClassifier)):
        theirs = model(200, random_state=0, n_jobs=4).fit(rows, labels).feature_importances_
        others = model(200, random_state=1, n_jobs=4).fit(rows, labels).feature_importances_
        plan = dict(trees=200, tries=tries, bootstrap=kind == "forest")
        found, _ = parts(run([request(kind, plan, rows, labels, [], ones, classes, 4)])[0], width, classes, 200)
        assert abs(found.sum() - 1) < 1e-9 and (found >= 0).all()
        # As close as scikit-learn is to itself with another seed, times 3.
        assert np.abs(found - theirs).max() <= 3 * np.abs(others - theirs).max(), (kind, np.abs(found - theirs).max(), np.abs(others - theirs).max())


def test_number_forests_on_real_data():
    rows, targets = load_diabetes(return_X_y=True)
    for kind, model in (("forest-mean", RandomForestRegressor), ("extra-mean", ExtraTreesRegressor)):
        theirs = model(200, random_state=0, n_jobs=4).fit(rows, targets).feature_importances_
        plan = dict(trees=200, bootstrap=kind == "forest-mean")
        found, _ = parts(run([request(kind, plan, rows, [], targets, np.ones(len(rows)), 1, 4)])[0], 10, 1, 200)
        assert np.abs(found - theirs).max() < 0.03, kind


def test_nothing_to_gain():
    rows = np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])
    for kind in ("tree", "forest", "extra"):
        same = run([request(kind, dict(trees=1), rows, [1, 1, 1], [], np.ones(3), 2)])[0]
        assert parts(same, 2, 2, 1)[0].tolist() == [0, 0]
    # A constant column gains nothing, and the other one everything.
    assert parts(run([request("tree", dict(trees=1), rows, [0, 1, 1], [], np.ones(3), 2)])[0], 2, 2, 1)[0].tolist() == [0, 1]
    assert run([request("tree", {}, np.zeros((0, 2)), [], [], [], 2, width=2)])[0].split()[:1] in (["none"], [to_word(0.0)])


def test_numbers_that_are_hard():
    """Rows with NaNs, infinities and very large numbers go down the trees that they made."""
    rng = np.random.default_rng(3)
    for seed in range(30):
        rows = rng.choice(SPECIAL, size=(20, 3))
        labels = rng.integers(0, 3, 20)
        line = run([request("forest", dict(seed=seed, tries=2, bootstrap=1), rows, labels, [], np.ones(20), 3)])[0]
        found, _ = parts(line, 3, 3, 3)
        assert (found >= -1e-12).all() and (abs(found.sum() - 1) < 1e-9 or not found.any())
