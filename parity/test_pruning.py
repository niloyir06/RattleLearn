"""Pruned trees and nodes with too few rows for a cut, against scikit-learn's `ccp_alpha` and `min_samples_split`.

scikit-learn cuts off the weakest branch again and again. The library goes once from the leaves to the root. Both should give
the smallest of the best trees, which the last tests also look for among all prunings of a tree.
"""

from fractions import Fraction

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.model_selection import GridSearchCV, KFold, PredefinedSplit
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import test_number_tree as of_numbers
import test_tree as of_classes
from harness import counts, floats, matrix, run, to_word, vector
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


# ---- The path itself


def steps_of(x, y, depth, least, weights, classes=0, tries=99, seed=0):
    weights = np.ones(len(x)) if weights is None else weights
    plan = f"{depth} {least} 2 {tries} {to_word(9.0)} {seed} {matrix(x)}"
    if classes:
        return floats(run([f"class-steps {x.shape[1]} {classes} {plan} {counts(y)} {vector(weights)}"])[0])
    return floats(run([f"number-steps {x.shape[1]} {plan} {vector(y)} {vector(weights)}"])[0])


def candidates(steps, most=10**9):
    return floats(run([f"step-candidates {most} {vector(steps)}"])[0])


def grouped(alphas):
    """Steps that differ only by rounding are one."""
    alphas = np.sort(np.maximum(alphas, 0))
    return alphas[np.append(True, np.diff(alphas) > 1e-9 * alphas[-1])]


def exact_steps(tree, x, y, weights):
    """The path by its definition, in fractions: the weakest branch goes, again and again."""
    y, weights = [Fraction(float(one)) for one in y], [Fraction(float(one)) for one in weights]

    def build(node, places):
        load = sum(weights[place] for place in places)
        alone = sum(weights[place] * y[place] for place in places) ** 2 / load
        if not isinstance(node, tuple):
            return [alone]
        low = [place for place in places if x[place, node[0]] <= node[1]]
        return [alone, build(node[2], low), build(node[3], [place for place in places if not x[place, node[0]] <= node[1]])]

    def visit(node, found):
        """What the leaves are worth, and how many they are. It puts what each branch brings per leaf into `found`."""
        if len(node) == 1:
            return node[0], 1
        (a, m), (b, n) = visit(node[1], found), visit(node[2], found)
        found.append(((a + b - node[0]) / (m + n - 1), node))
        return a + b, m + n

    whole, steps = build(tree, range(len(y))), [Fraction(0)]
    while len(whole) > 1:
        found = []
        visit(whole, found)
        price, weakest = min(found, key=lambda pair: pair[0])
        del weakest[1:]
        steps.append(price / sum(weights))
    return np.array([float(step) for step in steps])


@pytest.mark.parametrize("kind", ["none", "whole", "ordinary"])
def test_the_path_in_fractions(kind):
    rng = np.random.default_rng(109)
    for _ in range(25):
        size, depth, least = int(rng.integers(2, 60)), int(rng.integers(1, 12)), int(rng.integers(1, 5))
        x, y = made(rng, size, 2), rng.normal(size=size) * 10.0 ** rng.integers(-4, 5) + rng.normal()
        weights = some_weights(rng, size, kind)
        tree = of_numbers.read(run([of_numbers.request(x, y, x[:1], depth, least, weights)])[0], 1)[1]
        want = exact_steps(tree, x, y, np.ones(size) if weights is None else weights)
        ours = steps_of(x, y, depth, least, weights)
        # What the mean is rounded to can matter if all numbers are nearly equal.
        np.testing.assert_allclose(grouped(ours), grouped(want), rtol=1e-9, atol=1e-13 * want[-1])


@pytest.mark.parametrize("kind", ["none", "whole", "ordinary"])
def test_the_path_for_numbers(kind):
    rng, same = np.random.default_rng(105), 0
    for _ in range(40):
        size, depth, least = int(rng.integers(30, 250)), int(rng.integers(1, 12)), int(rng.integers(1, 9))
        x = made(rng, size, 2)
        y = (np.sin(x[:, 0] * 2) + rng.normal(size=size) * 0.6) * 10.0 ** rng.integers(-4, 5) + rng.normal()
        weights = some_weights(rng, size, kind)
        if not is_theirs(x, y, x[:5], depth, least, weights):
            continue
        same += 1
        model = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=least, random_state=0)
        theirs = grouped(model.cost_complexity_pruning_path(x, y, sample_weight=weights).ccp_alphas)
        ours = steps_of(x, y, depth, least, weights)
        assert ours[0] == 0 and (np.diff(ours) >= -1e-12 * ours[-1]).all()
        # scikit-learn subtracts the squares of the numbers themselves, which costs it digits if they are far from 0.
        np.testing.assert_allclose(grouped(ours), theirs, rtol=1e-9, atol=1e-9 * theirs[-1] + 1e-13 * (y**2).max())
    print(kind, same)
    assert same >= 10


def test_the_path_for_classes():
    same = 0
    for seed, (load, least) in enumerate([(load_iris, 5), (load_breast_cancer, 20), (load_wine, 10), (load_digits, 40)] * 5):
        x, labels = load(return_X_y=True)
        rng = np.random.default_rng([106, seed])
        rows = rng.permutation(len(x))[: len(x) * 2 // 3]
        x, labels, classes = short(x[rows]), labels[rows], int(labels.max()) + 1
        weights = rng.random(len(x)) + 0.5
        model = DecisionTreeClassifier(max_depth=9, min_samples_leaf=least, random_state=0)
        whole = model.fit(x, labels, sample_weight=weights).tree_
        line = run([of_classes.request(x, labels, x, classes, 9, weights, least)])[0]
        tree = of_classes.parse(iter(line.split()[len(x):]), classes)
        chances = np.array([of_classes.follow(tree, point) for point in x])
        if nodes(tree) != whole.node_count or not np.allclose(chances, model.predict_proba(x), rtol=1e-9, atol=1e-12):
            continue
        same += 1
        theirs = grouped(model.cost_complexity_pruning_path(x, labels, sample_weight=weights).ccp_alphas)
        np.testing.assert_allclose(grouped(steps_of(x, labels, 9, least, weights, classes)), theirs, rtol=1e-6, atol=1e-9 * theirs[-1])
    print(same)
    assert same >= 8


@pytest.mark.parametrize("what", ["classes", "numbers"])
def test_each_candidate_gives_the_next_tree(what):
    """From the whole tree to a single leaf, and each has fewer leaves than the last. This also holds with random features."""
    rng, count = np.random.default_rng(107), 0
    for seed in range(25):
        size = int(rng.integers(20, 160))
        x = made(rng, size, 4)
        weights = rng.random(size) + 0.2
        if what == "classes":
            y = np.append([0, 1, 2], rng.integers(0, 3, size - 3))
            steps = steps_of(x, y, 40, 2, weights, 3, 2, seed)
            ask = lambda alpha: of_classes.request(x, y, x[:1], 3, 40, weights, 2, 2, alpha, 2, seed)
            read = lambda line: of_classes.parse(iter(line.split()[1:]), 3)
        else:
            y = rng.normal(size=size) * 10.0 ** rng.integers(-9, 9)
            steps = steps_of(x, y, 40, 2, weights, 0, 2, seed)
            ask = lambda alpha: of_numbers.request(x, y, x[:1], 40, 2, weights, 2, alpha, 2, seed)
            read = lambda line: of_numbers.read(line, 1)[1]
        alphas = candidates(steps)
        assert len(alphas) == len(steps) and alphas[0] == 0
        sizes = [nodes(read(line)) for line in run([ask(alpha) for alpha in alphas])]
        assert sizes[-1] == 1
        near = np.diff(steps) <= 1e-9 * steps[-1]
        for before, after, is_near in zip(sizes, sizes[1:], near):
            assert after < before or (is_near and after == before)
        # The path of `n` leaves takes away `n - 1` of them.
        assert len(steps) <= (sizes[0] + 1) // 2
        count += len(steps)
    print(what, count)
    assert count > 300


def test_no_more_candidates_than_wanted():
    rng = np.random.default_rng(108)
    for _ in range(300):
        steps = np.append(0.0, np.sort(rng.random(int(rng.integers(0, 60)))))
        most = int(rng.integers(0, 70))
        every, some = candidates(steps), candidates(steps, most)
        np.testing.assert_array_equal(every, [*(np.sqrt(steps[:-1]) * np.sqrt(steps[1:])), steps[-1] * 2])
        assert len(some) <= max(most, 2) and some[-1] == every[-1] and some[0] == every[0]
        assert set(some) <= set(every) and (len(steps) > max(most, 2) or len(some) == len(every))
        assert len(some) >= min(len(every), max(most, 2)) / 2
        gaps = np.diff(np.flatnonzero(np.isin(every, some)))
        assert len(set(gaps[:-1])) <= 1 and (len(gaps) < 2 or gaps[-1] <= gaps[0])
    assert len(candidates([])) == 0
    np.testing.assert_array_equal(candidates([0.0]), [0.0])
    np.testing.assert_array_equal(candidates([4.0, 9.0], 0), [6.0, 18.0])


def test_a_tree_without_branches_has_one_step():
    x = np.arange(6.0)[:, None]
    np.testing.assert_array_equal(steps_of(x, np.full(6, 2.0), 5, 1, None), [0.0])
    np.testing.assert_array_equal(steps_of(x, [1] * 6, 5, 1, None, 2), [0.0])
    np.testing.assert_array_equal(steps_of(x, [0, 1] * 3, 0, 1, None, 2), [0.0])
    np.testing.assert_allclose(steps_of(x, [0, 0, 0, 1, 1, 1], 5, 1, None, 2), [0.0, 0.5])
    assert len(steps_of(np.zeros((0, 2)), [], 5, 1, None)) == 1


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


# ---- Finding out how much to prune


def prune_search(x, y, folds, points, classes=0, most=30, least=1):
    name, last = ("prune-classes", counts(y)) if classes else ("prune-numbers", vector(y))
    line = run([f"{name} {x.shape[1]} {classes} {most} 60 {least} 2 99 {to_word(0.0)} 0 {folds.max() + 1} {counts(folds)} "
                f"{matrix(x)} {matrix(points)} {last}"])[0].split()
    size = int(line[0])
    alphas = floats(" ".join(line[1 : size + 1]))
    return alphas, int(line[size + 1]), floats(" ".join(line[size + 2 : 2 * size + 2])), line[2 * size + 2 :]


def folds_of(size, count, seed):
    folds = np.zeros(size, dtype=int)
    for fold, (_, test) in enumerate(KFold(count, shuffle=True, random_state=seed).split(folds)):
        folds[test] = fold
    return folds


def test_the_search_for_numbers():
    """The same scores as `GridSearchCV` where trees have no ties, and the same choice."""
    rng, same = np.random.default_rng(110), 0
    for seed in range(12):
        size = int(rng.integers(80, 300))
        x = made(rng, size, 3)
        y = np.sin(x[:, 0] * 2) + rng.normal(size=size) * 0.4
        folds, points = folds_of(size, 4, seed), made(rng, 20, 3)
        alphas, best, means, answers = prune_search(x, y, folds, points, most=12, least=6)
        assert len(alphas) <= 12 and best == np.argmax(means)
        theirs = GridSearchCV(DecisionTreeRegressor(max_depth=60, min_samples_leaf=6, random_state=0), {"ccp_alpha": list(alphas)},
                              cv=PredefinedSplit(folds)).fit(x, y)
        their_means = theirs.cv_results_["mean_test_score"]
        if np.allclose(means, their_means, rtol=1e-9, atol=1e-9):
            same += 1
            assert theirs.best_index_ == best
            np.testing.assert_allclose(floats(" ".join(answers)), theirs.predict(points), rtol=1e-9, atol=1e-12)
        else:
            assert np.abs(means - their_means).max() < 0.1
    print(same)
    assert same >= 6


def test_the_search_on_real_data():
    """On rows that the search hasn't seen, the chosen tree is much smaller, and as good or better than the whole one."""
    x, y = load_diabetes(return_X_y=True)
    x, results = short(x), []
    for seed in range(4):
        train = folds_of(len(y), 3, seed) != 0
        alphas, best, means, answers = prune_search(x[train], y[train], folds_of(train.sum(), 5, seed), x[~train], most=25)
        whole = of_numbers.read(run([of_numbers.request(x[train], y[train], x[~train], 60, 1)])[0], (~train).sum())[0]
        error = lambda guess: np.mean((guess - y[~train]) ** 2)
        results.append((error(floats(" ".join(answers))), error(whole)))
        assert best > 0
    print(results)
    assert np.mean([mine < plain for mine, plain in results]) == 1
    x, labels = load_breast_cancer(return_X_y=True)
    x = short(x)
    alphas, best, means, _ = prune_search(x, labels, folds_of(len(x), 5, 0), x[:1], 2)
    theirs = GridSearchCV(DecisionTreeClassifier(random_state=0), {"ccp_alpha": list(alphas)}, cv=PredefinedSplit(folds_of(len(x), 5, 0))).fit(x, labels)
    print(means.max(), theirs.best_score_)
    assert abs(means.max() - theirs.best_score_) < 0.02 and best == np.argmax(means)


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
