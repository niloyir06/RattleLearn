"""Decision trees, against scikit-learn's.

Of equally good cuts scikit-learn takes a random one. So these compare node by node, and where the two trees differ, both
cuts have to be exactly as good. The nodes below such a place can't be compared with scikit-learn's, and are compared
with a plain search instead.
"""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier

from harness import counts, matrix, of_word, run


def request(x, labels, queries, classes, depth):
    return f"tree {x.shape[1]} {classes} {depth} {matrix(x)} {counts(labels)} {matrix(queries)}"


def parse(words, classes):
    if next(words) == "leaf":
        return np.array([of_word(next(words)) for _ in range(classes)])
    feature, threshold = int(next(words)), of_word(next(words))
    return feature, threshold, parse(words, classes), parse(words, classes)


def score(x, labels, classes, feature, threshold):
    left = x[:, feature] <= threshold
    sides = [np.bincount(labels[side], minlength=classes) for side in (left, ~left)]
    return sum((side**2).sum() / side.sum() if side.sum() else -np.inf for side in sides)


def best_score(x, labels, classes):
    """The best over all cuts."""
    return max(score(x, labels, classes, j, value) for j in range(x.shape[1]) for value in np.unique(x[:, j]))


def compare(node, theirs, at, x, labels, classes, depth, seen):
    """`theirs` is None once the trees have parted."""
    is_leaf = isinstance(node, np.ndarray)
    assert len(labels) > 0
    if theirs is not None:
        assert is_leaf == (theirs.children_left[at] == -1)
        assert theirs.n_node_samples[at] == len(labels)
    if is_leaf:
        np.testing.assert_array_equal(node, np.bincount(labels, minlength=classes) / len(labels))
        assert depth == 0 or len(set(labels)) == 1 or (x == x[0]).all()
        return
    assert depth > 0 and len(set(labels)) > 1
    feature, threshold, left, right = node
    mine = score(x, labels, classes, feature, threshold)
    if theirs is None:
        assert mine == best_score(x, labels, classes)
        seen["searched"] += 1
    elif (theirs.feature[at], theirs.threshold[at]) != (feature, threshold):
        assert mine == score(x, labels, classes, theirs.feature[at], theirs.threshold[at])
        seen["tied"] += 1
        theirs = None
    else:
        seen["same"] += 1
    goes = x[:, feature] <= threshold
    children = (theirs.children_left[at], theirs.children_right[at]) if theirs is not None else (None, None)
    compare(left, theirs, children[0], x[goes], labels[goes], classes, depth - 1, seen)
    compare(right, theirs, children[1], x[~goes], labels[~goes], classes, depth - 1, seen)


def follow(node, point):
    while not isinstance(node, np.ndarray):
        node = node[2] if point[node[0]] <= node[1] else node[3]
    return node


def check(x, labels, queries, classes, depth, line, seen):
    words = line.split()
    ours = np.array(words[: len(queries)], dtype=int)
    tree = parse(iter(words[len(queries) :]), classes)
    theirs = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(x, labels)
    ties = seen["tied"]
    compare(tree, theirs.tree_, 0, x, labels, classes, depth, seen)
    np.testing.assert_array_equal(ours, [follow(tree, point).argmax() for point in queries])
    if seen["tied"] == ties:
        np.testing.assert_array_equal(ours, theirs.predict(queries))
        seen["trees"] += 1


@pytest.mark.parametrize("depth", [1, 2, 4, 12])
def test_trees(depth):
    # scikit-learn rounds the samples to 32 bits, so these have no more to begin with.
    rng = np.random.default_rng(60 + depth)
    cases = []
    for _ in range(40):
        classes, width, height = int(rng.integers(2, 5)), int(rng.integers(1, 5)), int(rng.integers(20, 90))
        labels = np.concatenate([np.arange(classes), rng.integers(0, classes, height - classes)])
        x = (rng.normal(size=(classes, width))[labels] * 2 + rng.normal(size=(height, width))).astype(np.float32)
        queries = (rng.normal(size=(20, width)) * 2).astype(np.float32)
        cases.append((x, labels, queries, classes, depth))
    seen = dict(same=0, tied=0, searched=0, trees=0)
    for case, line in zip(cases, run([request(*case) for case in cases])):
        check(*case, line, seen)
    print(depth, seen)
    # Most trees part somewhere only because of a tie, but enough of the nodes have to be the same.
    assert seen["same"] >= 30 and seen["trees"] >= 5


def test_repeated_values_and_samples():
    rng = np.random.default_rng(70)
    seen = dict(same=0, tied=0, searched=0, trees=0)
    cases = []
    for _ in range(60):
        labels = np.concatenate([[0, 1], rng.integers(0, 2, 40)])
        x = rng.integers(0, 4, size=(42, 3)).astype(np.float32)
        cases.append((x, labels, x, 2, 6))
    for case, line in zip(cases, run([request(*case) for case in cases])):
        check(*case, line, seen)
    print(seen)


def test_real_data():
    seen = dict(same=0, tied=0, searched=0, trees=0)
    cases = []
    for load, depth in ((datasets.load_iris, 5), (datasets.load_wine, 4)):
        x, labels = load(return_X_y=True)
        x = x.astype(np.float32)
        cases.append((x[::2], labels[::2], x[1::2], int(labels.max()) + 1, depth))
    for case, line in zip(cases, run([request(*case) for case in cases])):
        check(*case, line, seen)
    print(seen)


def test_accuracy_is_like_scikit_learns():
    """However the ties fall, the trees have to be about as good."""
    x, labels = datasets.load_breast_cancer(return_X_y=True)
    x = x.astype(np.float32)[:, :10]
    train, test = slice(None, None, 2), slice(1, None, 2)
    line = run([request(x[train], labels[train], x[test], 2, 4)])[0]
    ours = (np.array(line.split()[: len(labels[test])], dtype=int) == labels[test]).mean()
    theirs = [
        DecisionTreeClassifier(max_depth=4, random_state=seed).fit(x[train], labels[train]).score(x[test], labels[test])
        for seed in range(20)
    ]
    assert min(theirs) - 0.02 <= ours


def test_no_samples_and_no_depth():
    assert run(["tree 2 2 3 0 0 0"])[0].split()[0] == "leaf"
    x, labels = np.array([[1.0], [2.0]]), np.array([0, 1])
    assert run([request(x, labels, x, 2, 0)])[0].split()[2] == "leaf"


def test_a_deep_tree():
    """Each sample is a class of its own, so all cuts are tied, and each takes off just the first sample."""
    x = np.arange(120.0).reshape(-1, 1) ** 2
    labels = np.arange(120)
    line = run([request(x, labels, x, 120, 500)])[0]
    np.testing.assert_array_equal(np.array(line.split()[:120], dtype=int), labels)
