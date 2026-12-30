"""Bins, fixed-point numbers, random forests and boosting: bit for bit against `histogram.py`, and against scikit-learn."""

import math

import numpy as np
import pytest
from sklearn import datasets
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import histogram as plain
from harness import SPECIAL, close, counts, floats, matrix, of_word, run, same_bits, to_word, vector
from test_tree import compare

FOREST = dict(trees=3, depth=5, least=1, tries=2, bins=16, seed=0, bootstrap=True)
BOOSTING = dict(rounds=4, depth=3, tries=3, bins=16, seed=0, rows=0, least=1.0, ridge=0.0, gain=0.0, rate=0.3)


def forest_request(kind, plan, classes, x, answers, points, threads=1, weights=None):
    settings = " ".join(str(int(plan[name])) for name in ("trees", "depth", "least", "tries", "bins", "seed", "bootstrap"))
    shown = counts(answers) if kind == "classes" else vector(answers)
    name, last = ("forest", "") if weights is None else ("forest-weighted", vector(weights))
    return f"{name} {kind} {settings} {classes} {x.shape[1]} {threads} {matrix(x)} {shown} {matrix(points)} {last}"


def boosting_request(kind, plan, classes, x, answers, points, threads=1, weights=None):
    settings = " ".join(str(int(plan[name])) for name in ("rounds", "depth", "tries", "bins", "seed", "rows"))
    settings += " " + " ".join(to_word(plan[name]) for name in ("least", "ridge", "gain", "rate"))
    shown = counts(answers) if kind == "classes" else vector(answers)
    name, last = ("boosting", "") if weights is None else ("boosting-weighted", vector(weights))
    return f"{name} {kind} {settings} {classes} {x.shape[1]} {threads} {matrix(x)} {shown} {matrix(points)} {last}"


def tree_of(words, slots):
    if next(words) == "leaf":
        return [of_word(next(words)) for _ in range(slots)]
    feature, cut = int(next(words)), of_word(next(words))
    return feature, cut, tree_of(words, slots), tree_of(words, slots)


def same_tree(ours, theirs):
    assert isinstance(ours, tuple) == isinstance(theirs, tuple), (ours, theirs)
    if not isinstance(ours, tuple):
        return same_bits(ours, theirs)
    assert ours[0] == theirs[0]
    same_bits(ours[1], theirs[1])
    same_tree(ours[2], theirs[2])
    same_tree(ours[3], theirs[3])


def of_words(words, count):
    return np.array([of_word(next(words)) for _ in range(count)])


def tables(seed, count):
    """Small tables with few different values, so that there are ties, and some with NaNs and infinities."""
    rng = np.random.default_rng(seed)
    for index in range(count):
        size, width = int(rng.integers(1, 40)), int(rng.integers(1, 5))
        x = rng.integers(0, int(rng.integers(2, 30)), size=(size, width)) / 4.0
        if index % 5 == 1:
            x = rng.normal(size=(size, width))
        if index % 5 == 2:
            x = rng.choice(SPECIAL, size=(size, width))
        yield rng, index, x


def weights_for(rng, size):
    """Ordinary weights, whole ones with zeros among them, and ones of very different sizes. At least one is above 0."""
    kind = rng.integers(0, 3)
    if kind == 0:
        weights = rng.random(size) * 3
    elif kind == 1:
        weights = rng.integers(0, 4, size=size).astype(float)
    else:
        weights = 10.0 ** rng.integers(-9, 9, size=size)
    weights[rng.integers(size)] = 2.0
    return weights.tolist()


def test_bins():
    requests, expected = [], []
    for rng, index, x in tables(1, 200):
        bins = int(rng.choice([1, 2, 5, 16, 255, 256]))
        requests.append(f"binning {x.shape[1]} {bins} {1 + index % 3} {matrix(x)}")
        expected.append(plain.binned(x, bins))
    x = np.random.default_rng(5).normal(size=(3000, 2))
    requests.append(f"binning 2 255 2 {matrix(x)}")
    expected.append(plain.binned(x, 255))
    for line, (cuts, codes) in zip(run(requests), expected):
        words = iter(line.split())
        for j, column in enumerate(cuts):
            assert int(next(words)) == len(column)
            same_bits(of_words(words, len(column)), column)
            assert [int(next(words)) for _ in codes] == [row[j] for row in codes]
        assert next(words, None) is None


def test_fixed_point():
    sizes = SPECIAL + [2.0**k for k in (-1000, -960, -5, 61, 62, 900)] + [1e5, 1e-5]
    numbers = SPECIAL + list(np.random.default_rng(2).normal(size=50))
    words = iter(run([f"fixed {vector(sizes)} {vector(numbers)}"])[0].split())
    for x in numbers:
        for size in sizes:
            scale = plain.scale_for(size)
            same_bits(of_word(next(words)), scale)
            assert int(next(words)) == plain.whole(x, scale), (x, size)


def test_softmax():
    rng = np.random.default_rng(3)
    rows = [rng.normal(size=n) * 10.0**rng.integers(-3, 4) for n in (1, 2, 3, 4, 5, 8, 9, 30)]
    for row, line in zip(rows, run([f"softmax {vector(row)}" for row in rows])):
        theirs = np.exp(row - row.max())
        close(floats(line), theirs / theirs.sum(), rtol=1e-14, atol=1e-300)


def test_forest_by_its_definition():
    requests, expected = [], []
    for rng, index, x in tables(4, 160):
        plan = dict(
            FOREST, depth=int(rng.integers(0, 7)), least=int(rng.choice([0, 1, 2, 3, 6])), tries=int(rng.integers(0, 6)),
            bins=int(rng.choice([2, 7, 255])), seed=int(rng.integers(0, 2**32)), bootstrap=bool(index % 3),
        )
        classes, points = int(rng.integers(1, 5)), np.vstack([x, rng.normal(size=(5, x.shape[1]))])
        weights = weights_for(rng, len(x)) if index % 4 > 1 else None
        if index % 2:
            labels = rng.integers(0, classes, size=len(x))
            requests.append(forest_request("classes", plan, classes, x, labels, points, 1 + index % 4, weights))
            expected.append((points, classes, None, plain.class_forest(x, labels, classes, plan, weights)))
        else:
            targets = np.round(rng.normal(size=len(x)), int(rng.integers(0, 17))) * 10.0 ** rng.integers(-5, 6)
            requests.append(forest_request("numbers", plan, 1, x, targets, points, 1 + index % 4, weights))
            expected.append((points, 1, *plain.number_forest(x, targets.tolist(), plan, weights)))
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
        assert next(words, None) is None


@pytest.mark.parametrize("weighted", [False, True])
def test_boosting_by_its_definition(weighted):
    def sigmoids(sums):
        return floats(run([f"sigmoids {vector(sums)}"])[0]).tolist()

    def softmax(sums):
        return [floats(line).tolist() for line in run([f"softmax {vector(row)}" for row in sums])]

    for rng, index, x in tables(6, 36):
        plan = dict(
            BOOSTING, depth=int(rng.integers(0, 6)), tries=int(rng.integers(1, 6)), bins=int(rng.choice([2, 7, 255])),
            seed=int(rng.integers(0, 2**32)), least=float(rng.choice([0.0, 0.01, 1.0, 3.0])), ridge=float(rng.choice([0.0, 0.7])),
            gain=float(rng.choice([0.0, 0.05])), rows=int(rng.choice([0, 1, 2, 5, 11])),
        )
        points, threads = np.vstack([x, rng.normal(size=(5, x.shape[1]))]), 1 + index % 3
        weights = weights_for(rng, len(x)) if weighted else None
        ones = weights or [1.0] * len(x)
        if index % 3 == 0:
            targets = rng.normal(size=len(x)) * 100
            base = plain.weighed_mean(ones, targets.tolist())
            trees, _ = plain.boosted(
                x, targets.tolist(), base, lambda y, sums: ([a - b for a, b in zip(y, sums)], [1.0] * len(y)), plan, ones)
            words = iter(run([boosting_request("numbers", plan, 1, x, targets, points, threads, weights)])[0].split())
            ours = of_words(words, len(points))
            same_bits(of_word(next(words)), base)
            same_bits(ours, [plain.plain_total((plain.leaf_of(tree, row)[0] for tree in trees), base) for row in points])
        elif index % 3 == 1:
            targets = rng.integers(0, 2, size=len(x)).astype(float)
            words = iter(run([boosting_request("chances", plan, 1, x, targets, points, threads, weights)])[0].split())
            ours, base = of_words(words, len(points)), of_word(next(words))
            share = min(max(np.average(targets, weights=ones), 10 * np.finfo(float).eps), 1 - 10 * np.finfo(float).eps)
            close(base, math.log(share / (1 - share)), rtol=1e-13, atol=1e-14)

            def slopes(y, sums):
                chances = sigmoids(sums)
                return [a - p for a, p in zip(y, chances)], [p * (1.0 - p) for p in chances]

            trees, _ = plain.boosted(x, targets.tolist(), base, slopes, plan, ones)
            same_bits(ours, sigmoids([plain.plain_total((plain.leaf_of(tree, row)[0] for tree in trees), base) for row in points]))
        else:
            labels, classes = rng.integers(0, 3, size=len(x)), 3
            words = iter(run([boosting_request("classes", plan, classes, x, labels, points, threads, weights)])[0].split())
            answers = [int(next(words)) for _ in points]
            chances = of_words(words, len(points) * classes).reshape(-1, classes)
            bases = of_words(words, classes)
            logs = np.log(np.clip(np.bincount(labels, ones, minlength=classes) / np.sum(ones), 10 * np.finfo(float).eps, 1))
            close(bases, logs - logs.mean(), rtol=1e-13, atol=1e-13)
            rounds, _ = plain.many_boosted(x, labels, bases.tolist(), softmax, plan, ones)
            sums = [[plain.plain_total((plain.leaf_of(trees[k], row)[0] for trees in rounds), bases[k]) for k in range(classes)] for row in points]
            same_bits(chances.ravel(), np.ravel(softmax(sums)))
            assert answers == [int(np.argmax(row)) for row in sums]
            trees = [tree for trees in rounds for tree in trees]
        for tree in trees:
            same_tree(tree_of(words, 1), tree)
        assert next(words, None) is None


def test_threads_change_nothing():
    """More than 4096 rows, so that each place that can use threads does."""
    rng = np.random.default_rng(8)
    x = np.round(rng.normal(size=(9000, 6)), 2)
    targets = x[:, 0] * x[:, 1] + np.sin(3 * x[:, 2]) + rng.normal(size=len(x)) / 5
    labels = np.digitize(targets, [-0.5, 0.5])
    plan = dict(FOREST, depth=9, tries=3, bins=255)
    boosting = dict(BOOSTING, depth=5, tries=6, bins=255)
    for kind, answers, classes in (("classes", labels, 3), ("numbers", targets, 1)):
        one, *others = run([forest_request(kind, plan, classes, x, answers, x, threads) for threads in (1, 2, 5)])
        assert all(line == one for line in others)
        one, *others = run([boosting_request(kind, boosting, classes, x, answers, x, threads) for threads in (1, 2, 5)])
        assert all(line == one for line in others)
    one, *others = run([boosting_request("chances", boosting, 1, x, labels > 0, x, threads) for threads in (1, 2, 5)])
    assert all(line == one for line in others)


def test_seeds_in_a_row_give_other_trees():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(60, 3)), rng.normal(size=60)
    seen = []
    for line in run([forest_request("numbers", dict(FOREST, trees=20, seed=seed), 1, x, y, x) for seed in range(6)]):
        words = iter(line.split())
        of_words(words, 61)
        seen += [str(tree_of(words, 1)) for _ in range(20)]
    assert len(set(seen)) == 120


def test_one_whole_tree_against_scikit_learn():
    """With each row once, all features and few enough values, a forest of one tree is a `DecisionTreeRegressor`."""
    rng = np.random.default_rng(9)
    for depth in (1, 3, 6):
        x = rng.permuted(np.tile(np.arange(250.0), (4, 1)), axis=1).T
        targets = rng.normal(size=250) + x[:, 1] / 50
        plan = dict(FOREST, trees=1, depth=depth, tries=4, bins=255, bootstrap=False)
        ours = floats(" ".join(run([forest_request("numbers", plan, 1, x, targets, x)])[0].split()[:250]))
        close(ours, DecisionTreeRegressor(max_depth=depth, random_state=0).fit(x, targets).predict(x), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("least", [0, 1, 2, 5, 30, 126])
def test_a_least_number_of_rows_against_scikit_learn(least, bootstrap, weighted):
    """`min_samples_leaf` counts the rows that were drawn and weigh something, however often and whatever they weigh."""
    rng = np.random.default_rng([least, bootstrap, weighted])
    for seed, depth in enumerate((2, 5, 30)):
        x = rng.permuted(np.tile(np.arange(250.0), (4, 1)), axis=1).T
        targets = rng.normal(size=250) + x[:, 1] / 50
        labels = np.digitize(targets, [1.5, 3.5])
        weights = rng.random(250) * 3 + 0.01 if weighted else rng.integers(1, 3, size=250) / 2 + 0.25
        weights[rng.random(250) < 0.2] = 0.0
        plan = dict(FOREST, trees=1, depth=depth, least=least, tries=4, bins=255, seed=seed, bootstrap=bootstrap)
        times = np.ones(250)
        if bootstrap:
            random = np.random.RandomState(plain.tree_key(seed, 0) % 2**32)
            times = np.bincount([random.randint(250) for _ in x], minlength=250)
        options = dict(max_depth=depth, min_samples_leaf=max(least, 1), random_state=0)
        requests = [forest_request("numbers", plan, 1, x, targets, x, weights=weights), forest_request("classes", plan, 3, x, labels, x, weights=weights)]
        numbers, shares = [line.split() for line in run(requests)]
        here = times * weights > 0
        theirs = DecisionTreeRegressor(**options).fit(x, targets, sample_weight=times * weights)
        close(floats(" ".join(numbers[:250]))[here], theirs.predict(x)[here], rtol=1e-8, atol=1e-8)
        # For classes, many cuts are equally good. Where the trees take different ones, `compare` checks that they are.
        # From there on, it checks that no cut would be better than ours.
        theirs = DecisionTreeClassifier(**options).fit(x, labels, sample_weight=times * weights)
        tree, seen = tree_of(iter(shares[1000:]), 3), dict(same=0, tied=0, searched=0)
        compare(with_arrays(tree), theirs.tree_, 0, x[here], labels[here], (times * weights)[here], 3, depth, seen, 1e-10, least)
        same_bits(floats(" ".join(shares[250:1000])), np.ravel([plain.leaf_of(tree, row) for row in x]))
        assert not isinstance(tree, tuple) or min(len(rows) for rows in leaves_of(tree, np.flatnonzero(here), x)) >= least


def with_arrays(tree):
    return (*tree[:2], with_arrays(tree[2]), with_arrays(tree[3])) if isinstance(tree, tuple) else np.array(tree)


def leaves_of(tree, rows, x):
    """The rows in each leaf."""
    if not isinstance(tree, tuple):
        return [rows]
    low = x[rows, tree[0]] <= tree[1]
    return leaves_of(tree[2], rows[low], x) + leaves_of(tree[3], rows[~low], x)


def test_a_large_least_number_of_rows_makes_one_leaf():
    x, targets = np.arange(20.0)[:, None], np.arange(20.0)
    for least, leaves in ((10, 2), (11, 1), (2**40, 1), (2**63, 1)):
        plan = dict(FOREST, trees=1, least=least, tries=1, bootstrap=False, bins=255, depth=1)
        words = iter(run([forest_request("numbers", plan, 1, x, targets, x)])[0].split())
        of_words(words, 21)
        assert len(leaves_of(tree_of(words, 1), np.arange(20), x)) == leaves


def first_difference(ours, nodes, at, rows, x):
    """The rows of the first node where the trees differ, and both cuts there. scikit-learn's is None at a leaf."""
    node = nodes[at]
    mine = ours[:2] if isinstance(ours, tuple) else None
    theirs = None if node["is_leaf"] else (int(node["feature_idx"]), float(node["num_threshold"]))
    if mine != theirs:
        return rows, mine, theirs
    if mine is None:
        return None
    low = x[rows, mine[0]] <= mine[1]
    left = first_difference(ours[2], nodes, node["left"], rows[low], x)
    return left or first_difference(ours[3], nodes, node["right"], rows[~low], x)


def worth_of(cut, rows, x, pulls, weights, ridge):
    low = np.zeros(len(rows), dtype=bool) if cut is None else x[rows, cut[0]] <= cut[1]
    return sum(pulls[rows[side]].sum() ** 2 / (weights[rows[side]].sum() + ridge) for side in (low, ~low) if side.any())


@pytest.mark.parametrize("depth, ridge", [(3, 0.0), (5, 0.0), (6, 1.5), (8, 0.0)])
@pytest.mark.parametrize("classes", [0, 2, 3])
def test_boosting_against_scikit_learn(depth, ridge, classes):
    """The same trees, until two cuts are equally good. scikit-learn's 32-bit sums choose one of those by their rounding."""
    rng, rate, rounds = np.random.default_rng(10), 0.1, 20
    x = rng.permuted(np.tile(np.arange(250.0), (5, 6)), axis=1).T
    y = np.sin(x[:, 0] / 30) + x[:, 1] / 100 * np.cos(x[:, 2] / 50) + rng.normal(size=len(x)) / 3
    options = dict(max_iter=rounds, max_depth=depth, max_leaf_nodes=None, learning_rate=rate, l2_regularization=ridge, early_stopping=False)
    plan = dict(BOOSTING, rounds=rounds, depth=depth, tries=5, bins=255, ridge=ridge, rate=rate, least=1e-3 if classes else 20.0)
    width = max(classes, 1) if classes != 2 else 1
    if classes:
        y = np.digitize(y, [0.5] if classes == 2 else [0.0, 1.0])
        model = HistGradientBoostingClassifier(min_samples_leaf=1, **options).fit(x, y)
        theirs = model.predict_proba(x)[:, 1] if classes == 2 else model.predict_proba(x).ravel()
    else:
        model = HistGradientBoostingRegressor(min_samples_leaf=20, **options).fit(x, y)
        theirs = model.predict(x)
    kind = {0: "numbers", 2: "chances", 3: "classes"}[classes]
    words = iter(run([boosting_request(kind, plan, max(classes, 1), x, y, x)])[0].split())
    if classes == 3:
        assert [int(next(words)) for _ in x] == list(np.reshape(theirs, (-1, 3)).argmax(1)) or depth > 3
    ours = of_words(words, len(theirs))
    sums = np.tile(of_words(words, width), (len(x), 1))
    for i in range(rounds):
        if classes == 3:
            chances = np.exp(sums) / np.exp(sums).sum(1, keepdims=True)
        else:
            chances = 1 / (1 + np.exp(-sums))
        pulls = (np.eye(3)[y] if classes == 3 else y[:, None]) - (chances if classes else sums)
        weights = chances * (1 - chances) if classes else np.ones_like(sums)
        for k in range(width):
            tree = tree_of(words, 1)
            found = first_difference(tree, model._predictors[i][k].nodes, 0, np.arange(len(x)), x)
            if found:
                rows, *cuts = found
                mine, other = [worth_of(cut, rows, x, pulls[:, k], weights[:, k], ridge) for cut in cuts]
                print("parted at round", i, "class", k, "rows", len(rows), "cuts", cuts, "worth", mine, other)
                assert abs(mine - other) < 1e-5 * max(1e-3, abs(mine))
                return
            sums[:, k] += [plain.leaf_of(tree, row)[0] for row in x]
    close(ours, theirs, rtol=1e-6, atol=1e-6)


SETS = [
    ("cancer", datasets.load_breast_cancer, 2), ("wine", datasets.load_wine, 3), ("digits", datasets.load_digits, 10),
    ("diabetes", datasets.load_diabetes, 0),
]


@pytest.mark.parametrize("least", [1, 5, 20])
@pytest.mark.parametrize("name, load, classes", SETS)
def test_as_good_as_scikit_learn_on_real_data(name, load, classes, least):
    """What is random differs, so this compares how good both are on rows that they haven't seen."""
    x, y = load(return_X_y=True)
    ours, theirs = {"forest": [], "boosting": []}, {"forest": [], "boosting": []}
    for seed in range(3):
        train, test, seen, truth = train_test_split(x, y, test_size=0.3, random_state=seed)
        tries = max(1, int(math.sqrt(x.shape[1]))) if classes else x.shape[1]
        plan = dict(FOREST, trees=60, depth=1000, least=least, tries=tries, bins=255, seed=seed)
        few = 20 if classes == 10 else 60
        boosting = dict(BOOSTING, rounds=few, depth=3, tries=x.shape[1], bins=255, rate=0.1, least=1e-3 if classes else 20.0)
        kinds = ("classes", "chances" if classes == 2 else "classes") if classes else ("numbers", "numbers")
        lines = run([
            forest_request(kinds[0], plan, classes or 1, train, seen, test, 4),
            boosting_request(kinds[1], boosting, classes or 1, train, seen, test, 4),
        ])
        options = dict(max_iter=few, max_depth=3, max_leaf_nodes=None, early_stopping=False)
        if classes:
            models = RandomForestClassifier(60, min_samples_leaf=least, random_state=seed), HistGradientBoostingClassifier(**options)
        else:
            models = RandomForestRegressor(60, min_samples_leaf=least, random_state=seed), HistGradientBoostingRegressor(**options)
        score = accuracy_score if classes else r2_score
        for which, kind, line, model in zip(ours, kinds, lines, models):
            words = line.split()[: len(test)]
            guess = np.array(words, dtype=int) if kind == "classes" else floats(" ".join(words))
            ours[which].append(score(truth, guess > 0.5 if kind == "chances" else guess))
            theirs[which].append(score(truth, model.fit(train, seen).predict(test)))
    for which in ours:
        print(name, which, np.mean(ours[which]), np.mean(theirs[which]))
        assert np.mean(ours[which]) > np.mean(theirs[which]) - 0.025
