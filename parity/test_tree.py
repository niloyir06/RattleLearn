"""Decision trees, against scikit-learn's.

Of equally good cuts scikit-learn takes a random one. So these compare node by node, and where the two trees differ, both
cuts have to be exactly as good. The nodes below such a place can't be compared with scikit-learn's, and are compared
with a plain search instead.
"""

import numpy as np
import pytest
from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier

from harness import counts, matrix, of_word, run, to_word, vector


def request(x, labels, queries, classes, depth, weights=None, least=1, split=2, alpha=0.0, tries=99, seed=0):
    limits = f"{x.shape[1]} {classes} {depth} {least} {split} {tries} {to_word(alpha)} {seed}"
    if weights is None:
        return f"tree {limits} {matrix(x)} {counts(labels)} {matrix(queries)}"
    return f"tree-weighted {limits} {matrix(x)} {counts(labels)} {vector(weights)} {matrix(queries)}"


def parse(words, classes):
    if next(words) == "leaf":
        return np.array([of_word(next(words)) for _ in range(classes)])
    feature, threshold = int(next(words)), of_word(next(words))
    return feature, threshold, parse(words, classes), parse(words, classes)


def score(x, labels, weights, classes, feature, threshold, least=1):
    left = x[:, feature] <= threshold
    if min(left.sum(), (~left).sum()) < least:
        return -np.inf
    sides = [np.bincount(labels[side], weights[side], minlength=classes) for side in (left, ~left)]
    return sum((side**2).sum() / side.sum() if side.sum() else -np.inf for side in sides)


def best_score(x, labels, weights, classes, least=1):
    """The best over all cuts."""
    return max(score(x, labels, weights, classes, j, value, least) for j in range(x.shape[1]) for value in np.unique(x[:, j]))


def subtree(tree, at):
    yield at
    if tree.children_left[at] != -1:
        yield from subtree(tree, tree.children_left[at])
        yield from subtree(tree, tree.children_right[at])


def compare(node, theirs, at, x, labels, weights, classes, depth, seen, close, least=1):
    """`theirs` is None once the trees have parted. `close` is how far apart two scores may be that count as equal."""
    is_leaf = isinstance(node, np.ndarray)
    assert len(labels) > 0
    if theirs is not None and is_leaf and theirs.children_left[at] != -1:
        # The Gini index of a single class can come out above 0 with weights, and then scikit-learn cuts on for nothing.
        assert close > 0 and len(set(labels)) == 1 and theirs.impurity[at] < max(1e-13, close)
        assert all(theirs.value[below, 0, labels[0]] == 1 for below in subtree(theirs, at))
        seen["pure"] = seen.get("pure", 0) + 1
    elif theirs is not None:
        assert is_leaf == (theirs.children_left[at] == -1)
        assert theirs.n_node_samples[at] == len(labels)
    if is_leaf:
        np.testing.assert_allclose(node, np.bincount(labels, weights, minlength=classes) / weights.sum(), rtol=close, atol=0)
        assert depth == 0 or len(set(labels)) == 1 or (x == x[0]).all() or best_score(x, labels, weights, classes, least) == -np.inf
        assert len(labels) >= least or at == 0
        return
    assert depth > 0 and len(set(labels)) > 1
    feature, threshold, left, right = node
    mine = score(x, labels, weights, classes, feature, threshold, least)
    assert mine > -np.inf
    if theirs is None:
        assert mine >= best_score(x, labels, weights, classes, least) * (1 - close)
        seen["searched"] += 1
    elif (theirs.feature[at], theirs.threshold[at]) != (feature, threshold):
        other = score(x, labels, weights, classes, theirs.feature[at], theirs.threshold[at], least)
        assert abs(mine - other) <= close * mine
        seen["tied"] += 1
        theirs = None
    else:
        seen["same"] += 1
    goes = x[:, feature] <= threshold
    children = (theirs.children_left[at], theirs.children_right[at]) if theirs is not None else (None, None)
    compare(left, theirs, children[0], x[goes], labels[goes], weights[goes], classes, depth - 1, seen, close, least)
    compare(right, theirs, children[1], x[~goes], labels[~goes], weights[~goes], classes, depth - 1, seen, close, least)


def follow(node, point):
    while not isinstance(node, np.ndarray):
        node = node[2] if point[node[0]] <= node[1] else node[3]
    return node


def check(x, labels, queries, classes, depth, line, seen, weights=None, close=0.0, least=1):
    words = line.split()
    ours = np.array(words[: len(queries)], dtype=int)
    tree = parse(iter(words[len(queries) :]), classes)
    theirs = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(least, 1), random_state=0).fit(x, labels, sample_weight=weights)
    ties = seen["tied"]
    weights = np.ones(len(x)) if weights is None else weights
    # Rows that weigh nothing are left out, also where they would move a threshold.
    kept = weights > 0
    compare(tree, theirs.tree_, 0, x[kept], labels[kept], weights[kept], classes, depth, seen, close, least)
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


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("least", [0, 2, 5, 20, 60])
def test_a_least_number_of_rows(least, weighted):
    """Rows count, whatever they weigh. One that weighs nothing doesn't."""
    rng, seen = np.random.default_rng([64, least]), dict(same=0, tied=0, searched=0, trees=0)
    cases, weights = [], []
    for _ in range(40):
        classes, height = int(rng.integers(2, 4)), int(rng.integers(20, 110))
        labels = np.concatenate([np.arange(classes), rng.integers(0, classes, height - classes)])
        x = (rng.normal(size=(classes, 3))[labels] + rng.normal(size=(height, 3))).astype(np.float32)
        own = rng.integers(0, 4, height).astype(float)
        own[:classes] = 1
        cases.append((x, labels, rng.normal(size=(20, 3)).astype(np.float32), classes, 6))
        weights.append(own if weighted else None)
    for case, own, line in zip(cases, weights, run([request(*case, own, least) for case, own in zip(cases, weights)])):
        check(*case, line, seen, own, 1e-12, least)
    print(least, seen)
    assert seen["trees"] >= 5 and (least == 60 or seen["same"] >= 20)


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
    for alpha in (0.0, 0.5):
        leaf = parse(iter(run([f"tree 2 2 3 1 2 9 {to_word(alpha)} 0 0 0 0"])[0].split()), 2)
        assert isinstance(leaf, np.ndarray) and np.isnan(leaf).all()
    x, labels = np.array([[1.0], [2.0]]), np.array([0, 1])
    assert run([request(x, labels, x, 2, 0)])[0].split()[2] == "leaf"


def test_a_deep_tree():
    """Each sample is a class of its own, so all cuts are tied, and each takes off just the first sample."""
    x = np.arange(120.0).reshape(-1, 1) ** 2
    labels = np.arange(120)
    line = run([request(x, labels, x, 120, 500)])[0]
    np.testing.assert_array_equal(np.array(line.split()[:120], dtype=int), labels)


# ---- Weights

# How far apart two scores may be that count as equal. The library keeps a weight to about one part in 2⁶¹ of the sum of
# all, and scikit-learn subtracts large sums from each other. Both show if some weights are a million times others.
CLOSE = {"whole": 0.0, "whole with zeros": 0.0, "wide": 1e-10}


def weights_of(kind, size, rng):
    return {
        "whole": lambda: rng.integers(1, 5, size).astype(float),
        "whole with zeros": lambda: rng.integers(0, 3, size).astype(float),
        "ordinary": lambda: rng.random(size) * 3,
        "wide": lambda: 10.0 ** rng.uniform(-3, 3, size),
        "tiny": lambda: rng.random(size) * 1e-200,
        "large": lambda: rng.random(size) * 1e200,
        "mostly zeros": lambda: np.where(rng.random(size) < 0.8, 0.0, rng.random(size)),
    }[kind]()


@pytest.mark.parametrize("depth", [1, 3, 12])
@pytest.mark.parametrize("kind", ["whole", "whole with zeros", "ordinary", "wide", "mostly zeros"])
def test_weighted_trees(kind, depth):
    rng = np.random.default_rng(600 + depth)
    cases, weights = [], []
    for index in range(40):
        classes, width, height = int(rng.integers(2, 5)), int(rng.integers(1, 5)), int(rng.integers(40, 90))
        own = weights_of(kind, height, rng)
        own[:classes] = np.maximum(own[:classes], 1.0)
        labels = np.concatenate([np.arange(classes), rng.integers(0, classes, height - classes)])
        x = (rng.normal(size=(classes, width))[labels] * 2 + rng.normal(size=(height, width))).astype(np.float32)
        if index % 4 == 0:
            x = np.round(x)
        cases.append((x, labels, (rng.normal(size=(20, width)) * 2).astype(np.float32), classes, depth))
        weights.append(own)
    seen = dict(same=0, tied=0, searched=0, trees=0)
    for case, own, line in zip(cases, weights, run([request(*case, own) for case, own in zip(cases, weights)])):
        check(*case, line, seen, own, CLOSE.get(kind, 1e-12))
    print(kind, depth, seen)
    assert seen["same"] >= 25


@pytest.mark.parametrize("kind", ["ordinary", "wide", "whole with zeros", "mostly zeros"])
def test_weighted_trees_on_real_data(kind):
    rng, seen = np.random.default_rng(61), dict(same=0, tied=0, searched=0, trees=0)
    cases, weights = [], []
    for load, depth in ((datasets.load_iris, 5), (datasets.load_wine, 4), (datasets.load_breast_cancer, 6)):
        x, labels = load(return_X_y=True)
        x, classes = x.astype(np.float32), int(labels.max()) + 1
        own = weights_of(kind, len(x[::2]), rng)
        own[[np.flatnonzero(labels[::2] == k)[0] for k in range(classes)]] += 0.5
        cases.append((x[::2], labels[::2], x[1::2], classes, depth))
        weights.append(own)
    for case, own, line in zip(cases, weights, run([request(*case, own) for case, own in zip(cases, weights)])):
        check(*case, line, seen, own, max(1e-12, CLOSE.get(kind, 0.0)))
    print(kind, seen)


def made(rng, size=70):
    labels = np.concatenate([np.arange(3), rng.integers(0, 3, size - 3)])
    return rng.integers(0, 12, size=(size, 3)) / 4.0 + labels[:, None] * 0.4, labels


def test_equal_weights_change_nothing():
    """Not even a bit of the answer, and however large they are."""
    rng = np.random.default_rng(62)
    for _ in range(30):
        x, labels = made(rng, int(rng.integers(4, 90)))
        lines = run([request(x, labels, x, 3, 6)] + [request(x, labels, x, 3, 6, np.full(len(x), w)) for w in (1.0, 2.0, 0.125, 2.0**-900, 2.0**900)])
        assert len(set(lines)) == 1


def test_a_weight_is_a_number_of_copies():
    rng = np.random.default_rng(63)
    for _ in range(30):
        x, labels = made(rng)
        times = rng.integers(0, 4, len(x))
        times[0] = 1
        one, other = run([
            request(x, labels, x, 3, 6, times.astype(float)),
            request(np.repeat(x, times, axis=0), np.repeat(labels, times), x, 3, 6),
        ])
        assert one == other


def test_rows_that_weigh_nothing_may_hold_anything():
    rng = np.random.default_rng(64)
    for _ in range(30):
        x, labels = made(rng)
        weights = weights_of("whole with zeros", len(x), rng)
        weights[0] = 1.0
        kept = weights > 0
        spoilt, wrong = x.copy(), labels.copy()
        spoilt[~kept] = rng.choice([np.nan, np.inf, -np.inf, 1e300, 0.3], size=spoilt[~kept].shape)
        wrong[~kept] = rng.integers(0, 9, (~kept).sum())
        lines = run([request(*part, x, 3, 6, own) for part, own in (((x, labels), weights), ((spoilt, wrong), weights), ((x[kept], labels[kept]), weights[kept]))])
        assert len(set(lines)) == 1


@pytest.mark.parametrize("kind", ["tiny", "large", "ordinary"])
def test_the_scale_of_the_weights_does_not_matter(kind):
    rng = np.random.default_rng(65)
    for _ in range(20):
        x, labels = made(rng)
        weights = weights_of(kind, len(x), rng)
        assert len(set(run([request(x, labels, x, 3, 6, weights * by) for by in (1.0, 2.0**-60, 2.0**60)]))) == 1


def test_the_order_of_the_rows_does_not_matter():
    """The sums are exact. Of cuts that are equally good the order may choose, so that only the scores at the root count."""
    rng = np.random.default_rng(66)
    for _ in range(20):
        size = 60
        x = rng.permuted(np.tile(np.arange(float(size)), (3, 1)), axis=1).T
        labels, weights = rng.integers(0, 3, size), rng.random(size) + 0.1
        new = rng.permutation(size)
        one, other = (parse(iter(line.split()[size:]), 3) for line in run([
            request(x, labels, x, 3, 1, weights), request(x[new], labels[new], x, 3, 1, weights[new])]))
        assert score(x, labels, weights, 3, *one[:2]) == pytest.approx(score(x, labels, weights, 3, *other[:2]), rel=1e-12)
