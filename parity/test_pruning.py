"""Pruned trees and nodes with too few rows for a cut, against scikit-learn's `ccp_alpha` and `min_samples_split`.

scikit-learn cuts off the weakest branch again and again. The library goes once from the leaves to the root. Both should give
the smallest of the best trees, which the last tests also look for among all prunings of a tree.
"""

from fractions import Fraction

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import test_number_tree as of_numbers
import test_tree as of_classes
from harness import run
from test_number_tree import short


def made(rng, *shape):
    """scikit-learn makes no cut between values that are less than 1e-7 apart, so these are not."""
    return short(rng.normal(size=shape).round(5))


def nodes(tree):
    return 1 + nodes(tree[2]) + nodes(tree[3]) if isinstance(tree, tuple) else 1


def some_weights(rng, size, kind):
    return {"none": lambda: None, "whole": lambda: rng.integers(1, 4, size).astype(float), "ordinary": lambda: rng.random(size) + 0.1}[kind]()


def between(alphas):
    """A number inside each gap of the path, away from its ends, where rounding decides."""
    alphas = np.unique(np.maximum(alphas, 0))
    gaps = [(low, high) for low, high in zip(alphas, alphas[1:]) if high - low > 1e-9 * alphas[-1]]
    return [(low + high) / 2 for low, high in gaps] + [alphas[-1] * 1.5]


def is_theirs(x, y, points, depth, least, weights):
    """Whether scikit-learn's whole tree is the same. Where it isn't, the first cuts that differ have to be equally good."""
    seen = of_numbers.check(run([of_numbers.request(x, y, points, depth, least, weights)])[0], x, y, points, depth, least, weights)
    assert seen["trees"] == 1 or seen["tied"] > 0
    return seen["trees"] == 1


@pytest.mark.parametrize("split", [0, 2, 9, 30, 1000])
@pytest.mark.parametrize("kind", ["none", "whole", "ordinary"])
def test_too_few_rows_for_a_cut(kind, split):
    rng, cases = np.random.default_rng([100, split]), []
    for _ in range(30):
        size = int(rng.integers(20, 150))
        x = made(rng, size, 2)
        y = np.sin(x[:, 0] * 2) + rng.normal(size=size)
        cases.append((x, y, made(rng, 30, 2), 9, 4, some_weights(rng, size, kind)))
    cases = [case for case in cases if is_theirs(*case)]
    assert len(cases) >= 10
    for (x, y, points, depth, least, weights), line in zip(cases, run([of_numbers.request(*case, split) for case in cases])):
        ours, tree = of_numbers.read(line, len(points))
        model = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=least, min_samples_split=max(split, 2), random_state=0)
        model.fit(x, y, sample_weight=weights)
        assert nodes(tree) == model.tree_.node_count
        np.testing.assert_allclose(ours, model.predict(points), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("split", [0, 3, 12, 50])
def test_too_few_rows_for_a_cut_with_classes(split):
    """Ties are common here, so this asks of each node what it had to do."""
    rng, cut = np.random.default_rng([101, split]), 0
    for _ in range(25):
        size = int(rng.integers(20, 120))
        x, labels = made(rng, size, 3), rng.integers(0, 3, size)
        tree = of_classes.parse(iter(run([of_classes.request(x, labels, x[:1], 3, 50, None, 1, split)])[0].split()[1:]), 3)
        ahead = [(tree, np.arange(size))]
        while ahead:
            node, places = ahead.pop()
            assert isinstance(node, tuple) == (len(places) >= max(split, 2) and len(set(labels[places])) > 1)
            if isinstance(node, tuple):
                low = x[places, node[0]] <= node[1]
                ahead += [(node[2], places[low]), (node[3], places[~low])]
                cut += 1
    assert cut >= 50


@pytest.mark.parametrize("kind", ["none", "whole", "ordinary"])
@pytest.mark.parametrize("least", [3, 8])
def test_every_step_of_the_path_for_numbers(kind, least):
    rng, sizes, same = np.random.default_rng([102, least]), set(), 0
    for _ in range(30):
        size = int(rng.integers(40, 200))
        x = made(rng, size, 2)
        y = (np.sin(x[:, 0] * 2) + rng.normal(size=size) * 0.6) * 10.0 ** rng.integers(-4, 5) + rng.normal()
        weights, points = some_weights(rng, size, kind), made(rng, 30, 2)
        if not is_theirs(x, y, points, 8, least, weights):
            continue
        same += 1
        base = dict(max_depth=8, min_samples_leaf=least, random_state=0)
        path = DecisionTreeRegressor(**base).cost_complexity_pruning_path(x, y, sample_weight=weights)
        alphas = between(path.ccp_alphas)
        for alpha, line in zip(alphas, run([of_numbers.request(x, y, points, 8, least, weights, 2, alpha) for alpha in alphas])):
            ours, tree = of_numbers.read(line, len(points))
            model = DecisionTreeRegressor(**base, ccp_alpha=alpha).fit(x, y, sample_weight=weights)
            assert nodes(tree) == model.tree_.node_count
            np.testing.assert_allclose(ours, model.predict(points), rtol=1e-9, atol=1e-9 * np.abs(y).max())
            sizes.add(nodes(tree))
        assert nodes(tree) == 1
    print(kind, least, same, sorted(sizes))
    assert same >= 5 and len(sizes) >= 10


@pytest.mark.parametrize("kind", ["none", "whole", "ordinary"])
def test_every_step_of_the_path_for_classes(kind):
    """Only where the whole trees are the same. Elsewhere scikit-learn has taken another one of equally good cuts."""
    rng, same = np.random.default_rng(103), 0
    for _ in range(60):
        size, classes = int(rng.integers(60, 200)), int(rng.integers(2, 4))
        x, labels = made(rng, size, 2), rng.integers(0, classes, size)
        labels = np.where(rng.random(size) < 0.7, (x[:, 0] > 0.2).astype(int), labels)
        weights = some_weights(rng, size, kind)
        base = dict(max_depth=4, min_samples_leaf=8, random_state=0)
        whole = DecisionTreeClassifier(**base).fit(x, labels, sample_weight=weights)
        width = whole.n_classes_
        alphas = [0.0, *between(whole.cost_complexity_pruning_path(x, labels, sample_weight=weights).ccp_alphas)]
        lines = run([of_classes.request(x, labels, x, width, 4, weights, 8, 2, alpha) for alpha in alphas])
        trees = [of_classes.parse(iter(line.split()[size:]), width) for line in lines]

        def equal(tree, model):
            chances = np.array([of_classes.follow(tree, point) for point in x])
            return nodes(tree) == model.tree_.node_count and np.allclose(chances, model.predict_proba(x), rtol=1e-9, atol=1e-12)

        if not equal(trees[0], whole):
            continue
        same += 1
        for alpha, tree in zip(alphas[1:], trees[1:]):
            assert equal(tree, DecisionTreeClassifier(**base, ccp_alpha=alpha).fit(x, labels, sample_weight=weights))
    print(kind, same)
    assert same >= 15


# ---- All prunings of a tree, with fractions


def exact(tree, x, places, worth):
    """For each number of leaves the most that a pruning with so many is worth, and that pruning's nodes."""
    out = {1: (worth(places), 1)}
    if isinstance(tree, tuple):
        low = [place for place in places if x[place, tree[0]] <= tree[1]]
        high = [place for place in places if not x[place, tree[0]] <= tree[1]]
        for m, (a, _) in exact(tree[2], x, low, worth).items():
            for n, (b, _) in exact(tree[3], x, high, worth).items():
                if m + n not in out or out[m + n][0] < a + b:
                    out[m + n] = a + b, 2 * (m + n) - 1
    return out


@pytest.mark.parametrize("what", ["classes", "numbers"])
def test_it_is_the_smallest_of_the_best(what):
    rng, sizes = np.random.default_rng(104), set()
    for _ in range(40):
        size = int(rng.integers(10, 70))
        x, points = rng.integers(0, 9, (size, 2)).astype(float), np.zeros((1, 2))
        labels, times = rng.integers(0, 3, size), rng.integers(1, 4, size)
        alphas = [0.0, *(rng.random(12) ** 3 * 0.1)]
        if what == "classes":
            lines = run([of_classes.request(x, labels, points, 3, 5, times.astype(float), 1, 2, alpha) for alpha in alphas])
            trees = [of_classes.parse(iter(line.split()[1:]), 3) for line in lines]
        else:
            lines = run([of_numbers.request(x, labels.astype(float), points, 5, 1, times.astype(float), 2, alpha) for alpha in alphas])
            trees = [of_numbers.read(line, 1)[1] for line in lines]

        def worth(places):
            load = int(times[places].sum())
            if what == "classes":
                return Fraction(sum(int(times[places][labels[places] == one].sum()) ** 2 for one in range(3)), load)
            return Fraction(int((times[places] * labels[places]).sum()) ** 2, load)

        prunings = exact(trees[0], x, list(range(size)), worth)
        for alpha, tree in zip(alphas[1:], trees[1:]):
            each = Fraction(alpha) * int(times.sum())
            best = max(value - each * leaves for leaves, (value, _) in prunings.items())
            assert (nodes(tree) + 1) // 2 == min(leaves for leaves, (value, _) in prunings.items() if value - each * leaves == best)
            sizes.add(nodes(tree))
    assert len(sizes) >= 8


# ---- What it is good for


def test_real_data():
    for load, alpha in ((load_iris, 0.01), (load_breast_cancer, 0.005)):
        x, labels = load(return_X_y=True)
        x, classes = short(x), int(labels.max()) + 1
        right = np.zeros((3, len(labels)))
        sizes = np.zeros(2)
        for train, test in KFold(5, shuffle=True, random_state=0).split(x):
            for row, by in enumerate((0.0, alpha)):
                words = run([of_classes.request(x[train], labels[train], x[test], classes, 30, None, 1, 2, by)])[0].split()
                right[row, test] = np.array([int(word) for word in words[: len(test)]]) == labels[test]
                sizes[row] += nodes(of_classes.parse(iter(words[len(test) :]), classes))
            right[2, test] = DecisionTreeClassifier(ccp_alpha=alpha, random_state=0).fit(x[train], labels[train]).predict(x[test]) == labels[test]
        print(load.__name__, right.mean(axis=1), sizes)
        assert sizes[1] < sizes[0] and right[1].mean() > right[2].mean() - 0.02


def test_pruning_helps_with_noise():
    x, y = load_diabetes(return_X_y=True)
    x, errors = short(x), np.zeros((3, len(y)))
    for train, test in KFold(5, shuffle=True, random_state=0).split(x):
        for row, alpha in enumerate((0.0, 100.0)):
            line = run([of_numbers.request(x[train], y[train], x[test], 50, 1, None, 2, alpha)])[0]
            errors[row, test] = (of_numbers.read(line, len(test))[0] - y[test]) ** 2
        errors[2, test] = (DecisionTreeRegressor(ccp_alpha=100.0, random_state=0).fit(x[train], y[train]).predict(x[test]) - y[test]) ** 2
    plain, trimmed, theirs = errors.mean(axis=1)
    print(plain, trimmed, theirs)
    assert trimmed < plain * 0.8 and trimmed < theirs * 1.05
