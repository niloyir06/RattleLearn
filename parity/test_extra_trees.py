"""Extremely randomized trees: bit for bit against `histogram.py`, and against scikit-learn.

scikit-learn draws other values. So it is compared where these change nothing, then by the average over many trees, and last by
how good both are on real data.
"""

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import kstest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import ExtraTreeClassifier, ExtraTreeRegressor

import histogram as plain
from harness import SPECIAL, close, counts, floats, matrix, of_word, run, same_bits, vector
from test_forest import SETS, leaves_of, of_words, same_tree, tables, tree_of, weights_for
from test_weights import fitted, weights_of

PLAN = dict(trees=3, depth=5, least=1, split=2, tries=2, seed=0, bootstrap=False)


def request(kind, plan, classes, x, answers, points, threads=1, weights=None):
    settings = " ".join(str(int(plan[name])) for name in ("trees", "depth", "least", "split", "tries", "seed", "bootstrap"))
    shown = counts(answers) if kind == "classes" else vector(answers)
    name, last = ("extra", "") if weights is None else ("extra-weighted", vector(weights))
    return f"{name} {kind} {settings} {classes} {x.shape[1]} {threads} {matrix(x)} {shown} {matrix(points)} {last}"


def numbers_of(line, points):
    """The answers, and the trees."""
    words = iter(line.split())
    answers = of_words(words, points)
    next(words)
    trees = []
    while True:
        try:
            trees.append(tree_of(words, 1))
        except StopIteration:
            return answers, trees


# ---- By its definition


@pytest.mark.parametrize("part", range(4))
def test_by_its_definition(part):
    requests, expected = [], []
    for rng, index, x in tables(40 + part, 150):
        plan = dict(
            PLAN, depth=int(rng.integers(0, 8)), least=int(rng.choice([0, 1, 2, 3, 6])), split=int(rng.choice([0, 1, 2, 3, 5, 12, 40])),
            tries=int(rng.integers(0, 6)), seed=int(rng.integers(0, 2**32)), bootstrap=bool(index % 3 == 0),
        )
        classes, points = int(rng.integers(1, 5)), np.vstack([x, rng.normal(size=(5, x.shape[1])), rng.choice(SPECIAL, size=(5, x.shape[1]))])
        weights = weights_for(rng, len(x)) if index % 4 > 1 else None
        if index % 2:
            labels = rng.integers(0, classes, size=len(x))
            requests.append(request("classes", plan, classes, x, labels, points, 1 + index % 4, weights))
            expected.append((points, classes, None, plain.class_forest(x, labels, classes, plan, weights, plain.extra_trees)))
        else:
            targets = np.round(rng.normal(size=len(x)), int(rng.integers(0, 17))) * 10.0 ** rng.integers(-5, 6)
            requests.append(request("numbers", plan, 1, x, targets, points, 1 + index % 4, weights))
            expected.append((points, 1, *plain.number_forest(x, targets.tolist(), plan, weights, plain.extra_trees)))
    grown = 0
    for line, (points, classes, base, trees) in zip(run(requests), expected):
        words = iter(line.split())
        if base is None:
            ours = [int(next(words)) for _ in points]
            shares = of_words(words, len(points) * classes).reshape(len(points), classes)
            for row, share, answer in zip(points, shares, ours):
                sums = np.zeros(classes)
                for tree in trees:
                    sums = sums + plain.leaf_of(tree, row)
                same_bits(share, sums / len(trees))
                assert np.isnan(sums).any() or answer == sums.argmax()
        else:
            ours = of_words(words, len(points))
            same_bits(of_word(next(words)), base)
            same_bits(ours, [base + plain.plain_total(plain.leaf_of(tree, row)[0] for tree in trees) / len(trees) for row in points])
        for tree in trees:
            same_tree(tree_of(words, classes), tree)
            grown += isinstance(tree, tuple)
        assert next(words, None) is None
    assert grown > 100


def test_threads_change_nothing():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(5000, 6))
    targets = x[:, 0] * x[:, 1] + np.sin(3 * x[:, 2]) + rng.normal(size=len(x)) / 5
    for bootstrap in (False, True):
        plan = dict(PLAN, trees=7, depth=30, tries=3, bootstrap=bootstrap)
        for kind, answers, classes in (("classes", np.digitize(targets, [-0.5, 0.5]), 3), ("numbers", targets, 1)):
            one, *others = run([request(kind, plan, classes, x, answers, x[:500], threads) for threads in (1, 2, 5, 8)])
            assert all(line == one for line in others)


def test_seeds_in_a_row_give_other_trees():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(50, 3)), rng.normal(size=50)
    for bootstrap in (False, True):
        lines = run([request("numbers", dict(PLAN, trees=20, seed=seed, bootstrap=bootstrap), 1, x, y, x) for seed in range(6)])
        trees = [str(tree) for line in lines for tree in numbers_of(line, 50)[1]]
        assert len(trees) == len(set(trees)) == 120


def test_a_whole_tree_knows_its_rows():
    """Without a limit, each leaf has one row, or equal ones."""
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(400, 5)), rng.normal(size=400)
    plan = dict(PLAN, trees=5, depth=1000, tries=2)
    answers, trees = numbers_of(run([request("numbers", plan, 1, x, y, x)])[0], len(x))
    close(answers, y, rtol=1e-9, atol=1e-9)
    assert all(len(leaf) == 1 for tree in trees for leaf in leaves_of(tree, np.arange(400), x))


def test_the_largest_numbers():
    """The distance between two values may be infinite. Then the cut is at the lower one."""
    for column in ([-1e308, 1e308, 1.7e308, -1.7e308], [5e-324, 0.0, -5e-324, 1e-323], [1.0, np.nextafter(1, 2), 1.0, np.nextafter(1, 0)]):
        x, y = np.array(column)[:, None], np.array([1.0, 2.0, 3.0, 4.0])
        plan = dict(PLAN, trees=20, depth=10, tries=1)
        answers, trees = numbers_of(run([request("numbers", plan, 1, x, y, x)])[0], 4)
        wanted = [y[x[:, 0] == value].mean() for value in x[:, 0]]
        close(answers, wanted, rtol=1e-12, atol=0)


# ---- What is drawn


def test_cuts_are_drawn_evenly():
    """The features, and the values between the least and the greatest one, however the rows lie in between."""
    rng = np.random.default_rng(3)
    x = np.exp(rng.normal(size=(60, 4)))
    plan = dict(PLAN, trees=4000, depth=1, tries=1)
    _, trees = numbers_of(run([request("numbers", plan, 1, x, rng.normal(size=60), x)])[0], 60)
    times = np.bincount([tree[0] for tree in trees], minlength=4)
    assert np.abs(times - 1000).max() < 130
    for feature in range(4):
        low, high = x[:, feature].min(), x[:, feature].max()
        places = [(tree[1] - low) / (high - low) for tree in trees if tree[0] == feature]
        assert kstest(places, "uniform").pvalue > 1e-3


def their_trees(kind, count, x, answers, weights, options, use):
    options, random, trees = dict(options), np.random.default_rng(7), []
    bootstrap = options.pop("bootstrap")
    for seed in range(count):
        own = weights
        if bootstrap:
            chances = None if weights is None else weights / weights.sum()
            own = np.bincount(random.choice(len(x), len(x), p=chances), minlength=len(x))
        trees.append(use(kind(random_state=seed, **options).fit(x, answers, sample_weight=own)))
    return np.array(trees)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("tries, depth, split", [(1, 2, 2), (2, 4, 2), (6, 3, 2), (2, 30, 25), (6, 30, 2)])
def test_the_average_of_many_trees_against_scikit_learn(tries, depth, split, bootstrap, weighted):
    """With a least number of rows, scikit-learn stops at the first feature that isn't constant, even if no cut there is allowed.
    Here the search goes on, as its documentation says, so those trees are larger. This has none.

    Two features are constant, and one has two values. Each average may be off by five times its own error.

    Their trees are made one by one, with rows that are drawn by their weights, as the forests of scikit-learn 1.9 do. The weights
    are whole, so that all sums are exact. Otherwise scikit-learn's rounding chooses among cuts that are equally good.
    """
    rng = np.random.default_rng(4)
    x = np.column_stack([rng.normal(size=80), np.exp(rng.normal(size=80)), np.full(80, 3.0), rng.integers(0, 2, 80), np.zeros(80), rng.random(80)])
    y = np.sin(2 * x[:, 0]) + x[:, 3] * x[:, 5] + rng.normal(size=80) / 5
    weights = np.ceil(8 * weights_of("ordinary", 80, 6)) if weighted else None
    points = np.vstack([x[:30], rng.normal(size=(30, 6))])
    count = 3000
    options = dict(max_features=tries, max_depth=depth, min_samples_split=split, bootstrap=bootstrap)
    plan = dict(PLAN, trees=count, depth=depth, split=split, tries=tries, bootstrap=bootstrap, seed=9)
    labels = np.digitize(y, [0.0, 0.7])
    lines = run([request("numbers", plan, 1, x, y, points, 8, weights), request("classes", plan, 3, x, labels, points, 8, weights)])
    each = their_trees(ExtraTreeRegressor, count, x, y, weights, options, lambda tree: tree.predict(points))
    error = 5 * each.std(axis=0) * math.sqrt(2 / count) + 1e-9
    assert (np.abs(floats(" ".join(lines[0].split()[:60])) - each.mean(axis=0)) < error).all()
    each = their_trees(ExtraTreeClassifier, count, x, labels, weights, options, lambda tree: tree.predict_proba(points))
    error = 5 * each.std(axis=0) * math.sqrt(2 / count) + 1e-3
    shares = floats(" ".join(lines[1].split()[60:240])).reshape(60, 3)
    assert (np.abs(shares - each.mean(axis=0)) < error).all()


# ---- Where the drawn values change nothing


def tidiness(times, classes):
    """How well the classes are apart on one side of a cut, as an exact number."""
    return Fraction(sum(int(times[classes == one].sum()) ** 2 for one in range(3)), int(times.sum()))


def takes_best_cuts(tree, x, labels, times, depth, least, split):
    """Whether each cut of a tree for three classes is as good as any other, and whether it only stops where it has to.

    Each feature has two values, and the rows count in whole numbers. So this is exact, also if several cuts are equally good.
    `tree` gives a node's cut, or `None` for a leaf, and the nodes below. The result is how many cuts there are.
    """
    cut, low, high = tree
    allowed = {}
    if depth > 0 and len(x) >= split and len(set(labels)) > 1:
        for feature in range(x.shape[1]):
            side = x[:, feature] <= x[:, feature].min()
            if min(side.sum(), (~side).sum()) >= max(least, 1):
                allowed[feature] = tidiness(times[side], labels[side]) + tidiness(times[~side], labels[~side])
    if cut is None:
        assert not allowed
        return 0
    feature, at = cut
    assert allowed[feature] == max(allowed.values())
    side = x[:, feature] <= at
    assert (side == (x[:, feature] <= x[:, feature].min())).all()
    return 1 + sum(
        takes_best_cuts(below(), x[rows], labels[rows], times[rows], depth - 1, least, split) for below, rows in ((low, side), (high, ~side)))


def our_node(tree):
    return ((tree[0], tree[1]), lambda: our_node(tree[2]), lambda: our_node(tree[3])) if isinstance(tree, tuple) else (None, None, None)


def their_node(tree, i=0):
    if tree.children_left[i] < 0:
        return None, None, None
    return (tree.feature[i], tree.threshold[i]), lambda: their_node(tree, tree.children_left[i]), lambda: their_node(tree, tree.children_right[i])


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("least, split", [(1, 2), (0, 0), (2, 2), (5, 2), (1, 7), (4, 30), (1, 251)])
def test_features_of_two_values_against_scikit_learn(least, split, bootstrap, weighted):
    """Any value between two others cuts in the same way. Random weights and targets see to it that no two cuts are equally good."""
    rng = np.random.default_rng([least, split, bootstrap, weighted])
    for seed, depth in enumerate((1, 3, 6, 100)):
        x = np.where(rng.random((250, 9)) < rng.random(9) * 0.6 + 0.2, rng.normal(size=9), rng.normal(size=9) + 5)
        y = x[:, 0] * x[:, 1] / 9 + rng.normal(size=250)
        labels = np.digitize(y, [0.0, 1.5])
        weights = rng.random(250) + 0.01
        if weighted:
            weights[rng.random(250) < 0.3] = 0.0
        plan = dict(PLAN, trees=1, depth=depth, least=least, split=split, tries=9, seed=seed, bootstrap=bootstrap)
        own = plain.tree_weights(weights, plan, 0)
        here = own > 0
        options = dict(
            n_estimators=1, max_depth=depth, min_samples_leaf=max(least, 1), min_samples_split=max(split, 2), max_features=None, random_state=0)
        lines = run([request("numbers", plan, 1, x, y, x, 1, weights), request("classes", plan, 3, x, labels, x, 1, weights)])
        theirs = ExtraTreesRegressor(**options).fit(x, y, sample_weight=own)
        close(floats(" ".join(lines[0].split()[:250]))[here], theirs.predict(x)[here], rtol=1e-8, atol=1e-8)
        theirs = ExtraTreesClassifier(**options).fit(x, labels, sample_weight=own)
        chances, others = floats(" ".join(lines[1].split()[250:1000])).reshape(250, 3)[here], theirs.predict_proba(x)[here]
        if not bootstrap:
            close(chances, others, rtol=1e-8, atol=1e-8)
            continue
        # Rows that were drawn count in whole numbers, so two cuts can be equally good. Then either one may win.
        words = iter(lines[1].split()[1000:])
        tree, those = tree_of(words, 3), (x[here], labels[here], own[here].astype(int), depth, least, split)
        assert next(words, None) is None
        cuts = takes_best_cuts(our_node(tree), *those)
        assert (takes_best_cuts(their_node(theirs.estimators_[0].tree_), *those) > 0) == (cuts > 0) == (here.sum() >= split)
        for row, share in zip(x[here], chances):
            same_bits(share, plain.leaf_of(tree, row))
        for leaf in leaves_of(tree, np.arange(here.sum()), x[here]):
            times = np.bincount(labels[here][leaf], own[here][leaf], minlength=3)
            close(chances[leaf], np.tile(times / times.sum(), (len(leaf), 1)), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("kind", ["ordinary", "wide", "tiny", "large"])
def test_estimators_with_weights(kind):
    rng = np.random.default_rng(12)
    x = rng.integers(0, 2, size=(200, 8)).astype(float)
    y = x[:, 0] + x[:, 1] * x[:, 2] + rng.normal(size=200) / 3
    weights = weights_of(kind, 200, 5)
    for depth in (2, 5):
        options = dict(n_estimators=1, max_depth=depth, random_state=0)
        theirs = ExtraTreesRegressor(max_features=None, **options).fit(x, y, sample_weight=weights).predict(x)
        np.testing.assert_allclose(fitted("extra-mean", x, y, rows=weights, settings=[1, depth, 8, 0]), theirs, rtol=1e-8, atol=1e-8)
        labels = np.digitize(y, [0.4, 1.0])
        theirs = ExtraTreesClassifier(max_features=None, **options).fit(x, labels, sample_weight=weights).predict_proba(x)
        _, chances = fitted("extra", x, labels, rows=weights, classes=3, settings=[1, depth, 8, 0])
        np.testing.assert_allclose(np.reshape(chances, theirs.shape), theirs, rtol=1e-8, atol=1e-8)


# ---- Real data


@pytest.mark.parametrize("least, split", [(1, 2), (5, 2), (1, 10)])
@pytest.mark.parametrize("name, load, classes", SETS)
def test_as_good_as_scikit_learn_on_real_data(name, load, classes, least, split):
    x, y = load(return_X_y=True)
    ours, theirs = [], []
    for seed in range(3):
        train, test, seen, truth = train_test_split(x, y, test_size=0.3, random_state=seed)
        tries = max(1, int(math.sqrt(x.shape[1]))) if classes else x.shape[1]
        plan = dict(PLAN, trees=100, depth=1000, least=least, split=split, tries=tries, seed=seed)
        line = run([request("classes" if classes else "numbers", plan, classes or 1, train, seen, test, 4)])[0].split()[: len(test)]
        options = dict(n_estimators=100, min_samples_leaf=least, min_samples_split=split, random_state=seed)
        model = ExtraTreesClassifier(**options) if classes else ExtraTreesRegressor(**options)
        score = accuracy_score if classes else r2_score
        ours.append(score(truth, np.array(line, dtype=int) if classes else floats(" ".join(line))))
        theirs.append(score(truth, model.fit(train, seen).predict(test)))
    print(name, np.mean(ours), np.mean(theirs))
    assert abs(np.mean(ours) - np.mean(theirs)) < 0.025
