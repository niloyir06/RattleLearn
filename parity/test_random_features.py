"""Single trees whose cuts choose from a few random features, as with scikit-learn's `max_features`.

The random numbers are not scikit-learn's, so the trees differ. `test_number_tree.py` compares them with the definition, to the
bit. These tests ask what has to be true of any such tree, and whether it is as good as scikit-learn's on rows it hasn't seen.
"""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import test_number_tree as of_numbers
import test_tree as of_classes
from harness import run
from test_number_tree import short


def nodes(tree):
    return [tree, *nodes(tree[2]), *nodes(tree[3])] if isinstance(tree, tuple) else []


def grown(x, labels, classes, depth=99, **others):
    line = run([of_classes.request(x, labels, x[:1], classes, depth, **others)])[0]
    return of_classes.parse(iter(line.split()[1:]), classes)


@pytest.mark.parametrize("weighted", [False, True])
def test_enough_features_leave_nothing_to_chance(weighted):
    x, labels = load_iris(return_X_y=True)
    weights = np.random.default_rng(0).random(len(x)) + 0.1 if weighted else None
    lines = {run([of_classes.request(x, labels, x, 3, 9, weights, tries=tries, seed=seed)])[0] for tries in (4, 5, 2**64 - 1) for seed in (0, 7)}
    assert len(lines) == 1
    lines = {run([of_classes.request(x, labels, x, 3, 9, weights, tries=2, seed=seed)])[0] for seed in range(20)}
    assert len(lines) >= 15
    # The seed alone decides, and 0 is the same as 1.
    one, other, none = (run([of_classes.request(x, labels, x, 3, 9, weights, tries=tries, seed=3)])[0] for tries in (1, 1, 0))
    assert one == other == none


@pytest.mark.parametrize("tries", [1, 2, 3, 5])
def test_each_cut_is_the_best_of_as_many_features(tries):
    """The rank of a cut among the features' best ones says how many were tried: it is the least of `tries` different ones."""
    rng, ranks, features = np.random.default_rng([110, tries]), [], []
    width = 6
    for seed in range(400):
        x, labels = rng.normal(size=(60, width)), rng.integers(0, 2, 60)
        tree = grown(x, labels, 2, depth=1, tries=tries, seed=seed)
        best = [of_classes.best_score(x[:, [j]], labels, np.ones(60), 2) for j in range(width)]
        mine = of_classes.score(x, labels, np.ones(60), 2, *tree[:2])
        assert mine == pytest.approx(best[tree[0]], rel=1e-12)
        ranks.append(sum(other > best[tree[0]] for other in best))
        features.append(tree[0])
    # The best of `tries` out of `width` ranks from 0 on is (width - tries) / (tries + 1) on average.
    mean, spread = (width - tries) / (tries + 1), np.std(ranks) / 20
    print(tries, np.mean(ranks), mean, spread)
    assert abs(np.mean(ranks) - mean) < 4 * spread and max(ranks) <= width - tries
    shares = np.bincount(features, minlength=width)
    assert (abs(shares - 400 / width) < 4.5 * np.sqrt(400 / width)).all()


def test_nodes_choose_apart_from_each_other():
    """All features are the same, so only chance decides. Parents, children and neighbours have to differ as often as they should."""
    column = np.random.default_rng(111).permutation(400.0 * np.arange(1, 301))
    x, y = np.repeat(column[:, None], 8, axis=1), column
    pairs = []
    for seed in range(12):
        tree = of_numbers.read(run([of_numbers.request(x, y, x[:1], 99, tries=1, seed=seed)])[0], 1)[1]
        for node in nodes(tree):
            below = [side[0] for side in node[2:] if isinstance(side, tuple)]
            pairs += [(node[0], one) for one in below] + ([tuple(below)] if len(below) == 2 else [])
    same = np.mean([one == other for one, other in pairs])
    print(len(pairs), same)
    assert abs(same - 1 / 8) < 4 * np.sqrt(7 / 64 / len(pairs))
    table = np.zeros((8, 8))
    np.add.at(table, tuple(np.transpose(pairs)), 1)
    expected = len(pairs) / 64
    assert ((table - expected) ** 2 / expected).sum() < 63 + 5 * np.sqrt(126)


def test_features_that_allow_no_cut_are_passed_over():
    """scikit-learn does this too: it looks at more features until one allows a cut."""
    rng = np.random.default_rng(112)
    for seed in range(40):
        x = np.full((50, 12), 2.5)
        x[:, 7] = rng.permutation(50)
        labels = (x[:, 7] > 20).astype(int)
        assert grown(x, labels, 2, tries=1, seed=seed)[:2] == (7, 20.5)
        theirs = DecisionTreeClassifier(max_features=1, random_state=seed).fit(x, labels).tree_
        assert (theirs.feature[0], theirs.threshold[0]) == (7, 20.5)
        # A feature whose cuts all leave a side too small doesn't count either.
        x[:, :7] = np.arange(50)[:, None] == 3
        assert grown(x, labels, 2, tries=2, seed=seed, least=10)[0] == 7
        assert isinstance(grown(np.full((9, 5), 1.0), np.arange(9) % 2, 2, tries=2, seed=seed), np.ndarray)


@pytest.mark.parametrize("load, tries", [(load_breast_cancer, 5), (load_digits, 8), (load_iris, 1)])
def test_as_good_as_scikit_learns(load, tries):
    x, labels = load(return_X_y=True)
    x, classes = short(x), int(labels.max()) + 1
    ours, theirs = [], []
    for seed in range(6):
        for train, test in KFold(5, shuffle=True, random_state=seed).split(x):
            request = of_classes.request(x[train], labels[train], x[test], classes, 99, tries=tries, seed=seed)
            ours.append((np.array(run([request])[0].split()[: len(test)], dtype=int) == labels[test]).mean())
            model = DecisionTreeClassifier(max_features=tries, random_state=seed).fit(x[train], labels[train])
            theirs.append(model.score(x[test], labels[test]))
    spread = np.sqrt((np.var(ours) + np.var(theirs)) / 30)
    print(np.mean(ours), np.mean(theirs), spread)
    assert abs(np.mean(ours) - np.mean(theirs)) < 4 * spread + 0.003


def test_as_good_as_scikit_learns_with_numbers():
    x, y = load_diabetes(return_X_y=True)
    x, ours, theirs = short(x), [], []
    for seed in range(8):
        for train, test in KFold(5, shuffle=True, random_state=seed).split(x):
            request = of_numbers.request(x[train], y[train], x[test], 6, 8, None, 20, 20.0, tries=3, seed=seed)
            ours.append(((of_numbers.read(run([request])[0], len(test))[0] - y[test]) ** 2).mean())
            model = DecisionTreeRegressor(max_depth=6, min_samples_leaf=8, min_samples_split=20, ccp_alpha=20.0, max_features=3, random_state=seed)
            theirs.append(((model.fit(x[train], y[train]).predict(x[test]) - y[test]) ** 2).mean())
    spread = np.sqrt((np.var(ours) + np.var(theirs)) / 40)
    print(np.mean(ours), np.mean(theirs), spread)
    assert abs(np.mean(ours) - np.mean(theirs)) < 4 * spread
