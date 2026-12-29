"""Decision trees for numbers, against scikit-learn's `DecisionTreeRegressor`.

Of equally good cuts scikit-learn takes a random one. So these compare node by node, and where the two trees differ, both
cuts have to be as good. The nodes below such a place are compared with a plain search instead.
"""

import math
import sys

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, make_friedman1
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

from harness import matrix, of_word, plain_dot, plain_sum, ragged, run, same_bits, to_word, vector, wild
from histogram import WORDS, between, divided, key_after, mix, scale_for, value, whole

CLOSE = 1e-9


def short(x):
    """scikit-learn rounds the samples to 32 bits, so these have no more to begin with."""
    return np.asarray(x, dtype=np.float32).astype(float)


def request(x, targets, points, depth, least=1, weights=None, split=2, alpha=0.0, tries=99, seed=0):
    weights = np.ones(len(x)) if weights is None else weights
    return f"tree-numbers {np.shape(x)[1]} {depth} {least} {split} {tries} {to_word(alpha)} {seed} {matrix(x)} {vector(targets)} {vector(weights)} {matrix(points)}"


def parse(words):
    if next(words) == "leaf":
        return of_word(next(words))
    feature, threshold = int(next(words)), of_word(next(words))
    return feature, threshold, parse(words), parse(words)


def read(line, count):
    words = line.split()
    return np.array([of_word(word) for word in words[:count]]), parse(iter(words[count:]))


def gain(x, y, weights, feature, threshold, least):
    """How much a cut takes from the squared error."""
    left = x[:, feature] <= threshold
    if min(left.sum(), (~left).sum()) < max(least, 1):
        return -np.inf
    a, b = weights[left].sum(), weights[~left].sum()
    return a * b / (a + b) * (np.average(y[left], weights=weights[left]) - np.average(y[~left], weights=weights[~left])) ** 2


def best_gain(x, y, weights, least):
    return max(gain(x, y, weights, j, cut, least) for j in range(x.shape[1]) for cut in np.unique(x[:, j]))


def compare(node, theirs, at, x, y, weights, depth, least, seen):
    """`theirs` is None once the trees have parted."""
    is_leaf = isinstance(node, float)
    spread = weights.sum() * np.abs(y).max() ** 2 + 1e-300
    if theirs is not None and is_leaf != (theirs.children_left[at] == -1):
        # Its squared error can round to just above 0 for equal numbers. And what a cut gains can round to just below 0.
        assert (y == y[0]).all() if is_leaf else gain(x, y, weights, *node[:2], least) <= 1e-12 * spread
        seen["rounded"] += 1
        theirs = None
    if theirs is not None:
        assert is_leaf == (theirs.children_left[at] == -1) and theirs.n_node_samples[at] == len(y)
        if is_leaf:
            np.testing.assert_allclose(node, theirs.value[at, 0, 0], rtol=CLOSE, atol=1e-12)
    if is_leaf:
        np.testing.assert_allclose(node, np.average(y, weights=weights), rtol=CLOSE, atol=1e-12)
        assert len(y) >= least or at == 0
        assert depth == 0 or (y == y[0]).all() or best_gain(x, y, weights, least) == -np.inf
        return
    assert depth > 0
    feature, threshold, left, right = node
    mine = gain(x, y, weights, feature, threshold, least)
    assert mine >= 0
    if theirs is None:
        assert mine >= best_gain(x, y, weights, least) - 1e-12 * spread
        seen["searched"] += 1
    elif (theirs.feature[at], theirs.threshold[at]) != (feature, threshold):
        assert abs(mine - gain(x, y, weights, theirs.feature[at], theirs.threshold[at], least)) <= 1e-12 * spread
        seen["tied"] += 1
        theirs = None
    else:
        seen["same"] += 1
    goes = x[:, feature] <= threshold
    children = (theirs.children_left[at], theirs.children_right[at]) if theirs is not None else (None, None)
    compare(left, theirs, children[0], x[goes], y[goes], weights[goes], depth - 1, least, seen)
    compare(right, theirs, children[1], x[~goes], y[~goes], weights[~goes], depth - 1, least, seen)


def follow(node, point):
    while not isinstance(node, float):
        node = node[2] if point[node[0]] <= node[1] else node[3]
    return node


def check(line, x, y, points, depth, least=1, weights=None, seen=None):
    seen = dict(same=0, tied=0, searched=0, trees=0, rounded=0) if seen is None else seen
    ours, tree = read(line, len(points))
    model = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=least, random_state=0).fit(x, y, sample_weight=weights)
    ties, weights = seen["tied"] + seen["rounded"], np.ones(len(x)) if weights is None else weights
    kept = weights > 0
    compare(tree, model.tree_, 0, x[kept], np.asarray(y)[kept], weights[kept], depth, least, seen)
    same_bits(ours, [follow(tree, point) for point in points])
    if seen["tied"] + seen["rounded"] == ties:
        np.testing.assert_allclose(ours, model.predict(points), rtol=CLOSE, atol=1e-12)
        seen["trees"] += 1
    return seen


def some_weights(rng, size, kind):
    return {
        "none": lambda: None,
        "whole": lambda: rng.integers(0, 4, size) + (np.arange(size) == 0).astype(float),
        "ordinary": lambda: rng.random(size) * 3 + 1e-3,
        "wide": lambda: 10.0 ** rng.uniform(-3, 3, size),
    }[kind]()


@pytest.mark.parametrize("least", [1, 2, 7])
@pytest.mark.parametrize("depth", [1, 3, 30])
@pytest.mark.parametrize("kind", ["none", "whole", "ordinary", "wide"])
def test_trees(kind, depth, least):
    rng, cases = np.random.default_rng([90, depth, least]), []
    for index in range(20):
        width, height = int(rng.integers(1, 6)), int(rng.integers(8, 120))
        x = short(rng.normal(size=(height, width)))
        if index % 3 == 0:
            x = np.round(x * 2)
        y = np.sin(x[:, 0]) * 3 + rng.normal(size=height) + index
        if index % 4 == 1:
            y = np.round(y)
        cases.append((x, y, short(rng.normal(size=(20, width))), depth, least, some_weights(rng, height, kind)))
    seen = None
    for case, line in zip(cases, run([request(*case) for case in cases])):
        seen = check(line, *case, seen)
    print(kind, depth, least, seen)
    assert seen["same"] >= 15 and seen["trees"] >= 2


@pytest.mark.parametrize("depth, least", [(4, 1), (8, 5), (100, 1), (100, 20)])
def test_real_data(depth, least):
    x, y = load_diabetes(return_X_y=True)
    x = short(x)
    print(check(run([request(x[::2], y[::2], x[1::2], depth, least)])[0], x[::2], y[::2], x[1::2], depth, least))


def test_as_good_as_scikit_learns_on_rows_it_has_not_seen():
    x, y = make_friedman1(1200, noise=0.5, random_state=3)
    folds = KFold(4)
    ours = np.empty(len(y))
    for train, test in folds.split(x):
        ours[test] = read(run([request(x[train], y[train], x[test], 9, 8)])[0], len(test))[0]
    theirs = cross_val_predict(DecisionTreeRegressor(max_depth=9, min_samples_leaf=8, random_state=0), x, y, cv=folds)
    mine, other = ((guess - y) ** 2 for guess in (ours, theirs))
    print(mine.mean(), other.mean(), y.var())
    assert mine.mean() < other.mean() * 1.02 and mine.mean() < y.var() / 3


@pytest.mark.parametrize("scale", [2.0**-900, 2.0**-60, 2.0**60, 2.0**900])
def test_the_size_of_the_numbers_changes_nothing(scale):
    """scikit-learn stops where the squared error is below 2e-16, however small the numbers are."""
    rng = np.random.default_rng(91)
    for _ in range(10):
        x, y, weights = rng.normal(size=(60, 3)), rng.normal(size=60), rng.random(60) + 0.1
        lines = run([request(x, y, x, 6, 2, weights), request(x, y * scale, x, 6, 2, weights), request(x, y, x, 6, 2, weights * scale)])
        plain, large, heavy = (read(line, 60)[0] for line in lines)
        same_bits(large, plain * scale)
        same_bits(heavy, plain)


def test_a_whole_tree_knows_its_own_rows():
    rng = np.random.default_rng(92)
    x, y = rng.normal(size=(700, 2)), rng.normal(size=700) * 1e3
    np.testing.assert_allclose(read(run([request(x, y, x, 10_000)])[0], 700)[0], y, rtol=1e-12, atol=1e-12)
    # Each cut takes off just one row. All numbers are whole multiples of one unit, which is 2⁻⁶² of their sum or so.
    x = np.arange(25.0)[:, None]
    ours, tree = read(run([request(x, 4.0 ** x[:, 0], x, 10_000)])[0], 25)
    np.testing.assert_allclose(ours, 4.0 ** x[:, 0], atol=1e-15 * 4.0**24, rtol=0)
    assert tree[1] == 23.5 and tree[2][1] == 22.5 and tree[2][2][1] == 21.5


def test_equal_numbers_make_one_leaf():
    x = np.arange(6.0)[:, None]
    for y in (np.full(6, 0.1), np.array([0.0, -0.0, 0.0, -0.0, 0.0, 0.0])):
        ours, tree = read(run([request(x, y, x, 5)])[0], 6)
        assert isinstance(tree, float) and abs(tree - y[0]) < 1e-15 and len(set(ours.tolist())) == 1
    tree = read(run([request(x, [1, 1, 1, 5, 5, 5], x, 5)])[0], 6)[1]
    assert tree == (0, 2.5, 1.0, 5.0)


def test_a_weight_is_a_number_of_copies():
    """But a row counts once for the least number of rows, as in scikit-learn."""
    rng = np.random.default_rng(93)
    for _ in range(20):
        x, y, times = rng.normal(size=(50, 2)), rng.normal(size=50), rng.integers(0, 4, 50)
        times[0] = 1
        lines = run([request(x, y, x, 5, 1, times.astype(float)), request(np.repeat(x, times, 0), np.repeat(y, times), x, 5)])
        one, other = (read(line, 50)[0] for line in lines)
        np.testing.assert_allclose(one, other, rtol=1e-12, atol=1e-12)


# ---- By the definition, to the bit


def item(items, i):
    return float(items[i]) if i < len(items) else 0.0


def unit_of(xs):
    low, high = (min(xs), max(xs)) if len(xs) else (math.inf, -math.inf)
    return scale_for(float(len(xs)) * (low if low + high < 0 else high))


def purity(marks, least):
    load = sum(load for _, load in marks) % WORDS
    if len(marks) < least or load == 0:
        return -math.inf
    pull = value(sum(pull for pull, _ in marks) % WORDS)
    return divided(0.0 + pull * pull, value(load))


def worth(marks):
    pull, load = (sum(mark[k] for mark in marks) % WORDS for k in (0, 1))
    return divided(0.0 + value(pull) * value(pull), value(load))


def trimmed(tree, x, places, marks, bar, leaf):
    """The pruned tree, what its leaves are worth, and how many they are."""
    alone = leaf(places), worth([marks[place] for place in places]), 1.0
    if isinstance(tree, float):
        return alone
    j, cut, low, high = tree
    low = trimmed(low, x, [place for place in places if x[place][j] <= cut], marks, bar, leaf)
    high = trimmed(high, x, [place for place in places if not x[place][j] <= cut], marks, bar, leaf)
    both, leaves = low[1] + high[1], low[2] + high[2]
    return ((j, cut, low[0], high[0]), both, leaves) if bar * (leaves - 1.0) < both - alone[1] else alone


def leaf_of(marks, places, base, rate):
    pull, load = (value(sum(marks[place][k] for place in places) % WORDS) for k in (0, 1))
    return base + divided(pull, load) * rate


def tried(best_by, width, tries, key):
    """The best cut by any of `tries` features in a random order, or by the first one after them that has any."""
    if tries >= width:
        return max((best_by(j) for j in range(width)), key=lambda found: found[0], default=(-math.inf, None, None))
    order, base, best = list(range(width)), key_after(key, 3), (-math.inf, None, None)
    for i in range(width):
        if i >= tries and best[0] > -math.inf:
            break
        j = i + key_after(base, i) % (width - i)
        order[i], order[j] = order[j], order[i]
        found = best_by(order[i])
        best = found if best[0] < found[0] else best
    return best


def by_definition(x, y, weights, places, marks, depth, least, split, base, rate, tries, key):
    def parts(j, cut):
        low = [place for place in places if x[place][j] <= cut]
        return low, [place for place in places if not x[place][j] <= cut]

    def leaf():
        return leaf_of(marks, places, base, rate)

    if depth == 0 or len(places) < split or len({y[place] for place in places}) <= 1:
        return leaf()
    def best_by(j):
        best = (-math.inf, None, None)
        for place in places:
            here = x[place][j]
            cut = between(here, min((x[other][j] for other in places if here < x[other][j]), default=math.inf))
            low, high = parts(j, cut)
            score = purity([marks[p] for p in low], least) + purity([marks[p] for p in high], least)
            if best[0] < score:
                best = score, j, cut
        return best

    best = tried(best_by, len(x[0]), tries, key)
    if best[1] is None:
        return leaf()
    low, high = parts(*best[1:])
    return best[1], best[2], *(
        by_definition(x, y, weights, side, marks, depth - 1, least, split, base, rate, tries, key_after(key, step))
        for step, side in ((1, low), (2, high))
    )


def flat(tree):
    return [tree] if isinstance(tree, float) else [tree[0], tree[1], *flat(tree[2]), *flat(tree[3])]


@pytest.mark.parametrize("few", [False, True])
def test_the_definition_to_the_bit(few):
    rng, cases = np.random.default_rng(94), []
    for index in range(90):
        height, width = int(rng.integers(1, 26)), int(rng.integers(1, 7 if few else 4))
        x = rng.integers(0, 6, (height, width)) / 2 if index % 2 else rng.normal(size=(height, width))
        if index % 5 == 0:
            x[:, rng.integers(0, width, width // 2)] = 1.5
        y = (rng.integers(0, 4, height).astype(float) if index % 3 else rng.normal(size=height)) * 10.0 ** rng.integers(-30, 30)
        weights = some_weights(rng, height, ["none", "whole", "ordinary", "wide"][index % 4])
        cases.append((x, y, x, int(rng.integers(0, 7)), int(rng.integers(0, 5)), np.ones(height) if weights is None else weights,
                      int(rng.integers(0, 9)), float(rng.choice([0.0, 0.003, 0.03, 0.3])) * float(np.var(y)),
                      int(rng.integers(0, 4)) if few else 9, int(rng.integers(0, 2**32))))
    seen = 0
    for (x, y, _, depth, least, weights, split, alpha, tries, seed), line in zip(cases, run([request(*case) for case in cases])):
        base = divided(plain_dot(weights, y), plain_sum(weights))
        pulls = [float(w) * (float(t) - base) for w, t in zip(weights, y)]
        scale, unit = unit_of(pulls), unit_of([float(w) for w in weights])
        marks = [(whole(pull, scale), whole(float(w), unit)) for pull, w in zip(pulls, weights)]
        places = [i for i in range(len(x)) if marks[i][1]]
        want = by_definition((x + 0.0).tolist(), (y + 0.0).tolist(), weights, places, marks, depth, least, split, base, divided(unit, scale), tries, mix(seed))
        ratio = divided(scale, unit)
        bar = alpha * ratio * ratio * value(sum(load for _, load in marks) % WORDS)
        if 0 < bar:
            whole_tree, want = want, trimmed(want, (x + 0.0).tolist(), places, marks, bar, lambda some: leaf_of(marks, some, base, divided(unit, scale)))[0]
            seen += flat(whole_tree) != flat(want)
        same_bits(flat(read(line, len(x))[1]), flat(want))
    assert seen >= 10


def test_odd_input_survives():
    rng, requests = np.random.default_rng(95), []
    for _ in range(300):
        height, width = int(rng.integers(0, 12)), int(rng.integers(0, 5))
        x, points = (ragged(rng, wild(rng, size, width), width) for size in (height, 3))
        targets, weights = (wild(rng, 1, int(rng.integers(0, 13)))[0] for _ in range(2))
        requests.append(f"tree-numbers {int(rng.integers(0, 5))} {int(rng.integers(0, 6))} {int(rng.integers(0, 6))} {int(rng.integers(0, 6))} {int(rng.integers(0, 6))} {to_word(rng.choice([0.0, 0.1, np.nan, np.inf]))} {int(rng.integers(0, 9))} {matrix(x)} {vector(targets)} {vector(weights)} {matrix(points)}")
    assert len(run(requests)) == len(requests)


sys.setrecursionlimit(20_000)
