"""Early stopping, the least number of rows in a leaf, and weights in cross-validation, against scikit-learn."""

import math

import numpy as np
import pytest
from sklearn import config_context
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer, r2_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import histogram as plain
from harness import SPECIAL, close, counts, floats, matrix, of_word, run, same_bits, to_word, vector
from test_forest import BOOSTING, boosting_request, first_difference, of_words, same_tree, tree_of, weights_for, worth_of

KINDS = {0: "numbers", 2: "chances", 3: "classes"}


def plan_words(plan):
    return " ".join([*(str(int(plan[name])) for name in ("rounds", "depth", "tries", "bins", "seed", "rows")),
                     *(to_word(plan[name]) for name in ("least", "ridge", "gain", "rate"))])


def until_request(kind, plan, classes, x, y, held_x, held_y, patience, tolerance, points, shares=None, held_shares=None, threads=2, judge=None):
    shown = counts if kind == "classes" or (judge and kind != "numbers") else vector
    shares = np.ones(len(x)) if shares is None else shares
    held_shares = np.ones(len(held_x)) if held_shares is None else held_shares
    return " ".join([*(["until_by", kind, judge] if judge else ["until", kind]), plan_words(plan), str(classes), str(x.shape[1]), str(threads), str(patience), to_word(tolerance),
                     matrix(x), vector(shares), matrix(held_x), vector(held_shares), matrix(points), shown(y), shown(held_y)])


def read(line, kind, classes, points, width=None):
    """The answers or chances, the bases, and the trees of each round."""
    words = iter(line.split())
    if kind == "classes":
        for _ in range(points):
            next(words)
    each = classes if kind == "classes" else 1
    answers, bases, trees = of_words(words, points * each).reshape(points, each), of_words(words, each), []
    for word in words:
        trees.append(tree_of(iter_with(word, words), 1))
    assert len(trees) % each == 0
    return answers, bases, [trees[i:i + each] for i in range(0, len(trees), each)]


def iter_with(first, rest):
    yield first
    yield from rest


def made(seed, classes, size=400, noise=0.6):
    """Few enough levels that both libraries have the same bins, and noise enough that the loss rises again."""
    rng = np.random.default_rng(seed)
    x = rng.permuted(np.tile(np.arange(size / 2), (4, 2)), axis=1).T
    y = np.sin(x[:, 0] / 25) + x[:, 1] / size + rng.normal(size=size) * noise
    if classes:
        y = np.digitize(y, [0.4] if classes == 2 else [0.0, 0.9])
    return x, y, rng


def scikit(classes, **options):
    kind = HistGradientBoostingClassifier if classes else HistGradientBoostingRegressor
    return kind(max_leaf_nodes=None, l2_regularization=0.0, **options)


def parted(model, rounds, bases, x, y, classes, shares=None):
    """Whether some tree differs from scikit-learn's. The first one that does may only do so where two cuts are equally good.

    scikit-learn's 32-bit sums choose one of those by their rounding, and all later trees depend on it.
    """
    shares = np.ones(len(x)) if shares is None else shares
    sums = np.tile(bases, (len(x), 1))
    for i, trees in enumerate(rounds[:model.n_iter_]):
        chances = 1 / (1 + np.exp(-sums)) if classes == 2 else np.exp(sums) / np.exp(sums).sum(1, keepdims=True)
        pulls = (np.eye(3)[y] - chances if classes == 3 else y[:, None] - (chances if classes else sums)) * shares[:, None]
        weights = (chances * (1 - chances) if classes else np.ones_like(sums)) * shares[:, None]
        for k, tree in enumerate(trees):
            found = first_difference(tree, model._predictors[i][k].nodes, 0, np.arange(len(x)), x)
            if found:
                rows, *cuts = found
                mine, other = [worth_of(cut, rows, x, pulls[:, k], weights[:, k], 0.0) for cut in cuts]
                assert abs(mine - other) < 1e-6 * abs(mine), (i, k, cuts, mine, other)
                return True
        sums = sums + [[plain.leaf_of(tree, row)[0] for tree in trees] for row in x]
    return False


# ---- Early stopping


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("patience, tolerance", [(1, 1e-7), (3, 1e-7), (5, 0.01), (10, 0.0)])
@pytest.mark.parametrize("classes", [0, 2, 3])
def test_early_stopping_against_scikit_learn(classes, patience, tolerance, weighted):
    """With the same held rows, both do the same number of rounds, and answer the same."""
    stops, ties = [], 0
    for seed in range(6):
        x, y, rng = made(seed, classes)
        x, held_x, y, held_y = x[:300], x[300:], y[:300], y[300:]
        shares, held_shares = (rng.random(300) + 0.1, rng.random(100) * 5) if weighted else (None, None)
        model = scikit(classes, max_iter=120, max_depth=3, learning_rate=0.2, min_samples_leaf=20, early_stopping=True, scoring="loss",
                       n_iter_no_change=patience, tol=tolerance)
        model.fit(x, y, sample_weight=shares, X_val=held_x, y_val=held_y, sample_weight_val=held_shares)
        plan = dict(BOOSTING, rounds=120, depth=3, tries=4, bins=255, rows=20, least=1e-3, rate=0.2)
        line = run([until_request(KINDS[classes], plan, max(classes, 1), x, y, held_x, held_y, patience, tolerance, held_x, shares, held_shares)])[0]
        ours, bases, trees = read(line, KINDS[classes], classes, 100)
        if parted(model, trees, bases, x, y, classes, shares):
            ties += 1
            continue
        theirs = model.predict_proba(held_x) if classes else model.predict(held_x)[:, None]
        assert len(trees) == model.n_iter_
        close(ours, theirs[:, 1:] if classes == 2 else theirs, rtol=2e-5, atol=2e-5)
        stops.append(len(trees))
    assert ties <= 3 and min(stops) < 120, "too few fits to show anything"


JUDGES = [(0, "r2", "r2"), (0, "error", "neg_mean_squared_error"), (2, "accuracy", "accuracy"), (2, "area", "roc_auc"), (2, "log", "neg_log_loss"),
          (3, "accuracy", "accuracy"), (3, "log", "neg_log_loss")]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("patience, tolerance", [(1, 1e-7), (4, 1e-7), (8, 0.003)])
@pytest.mark.parametrize("classes, judge, scoring", JUDGES)
def test_stopping_by_a_score_against_scikit_learn(classes, judge, scoring, patience, tolerance, weighted):
    """`scoring` decides when to stop, with the weights of the held rows, and the trees still learn by the loss."""
    stops, others, ties = [], [], 0
    for seed in range(6):
        x, y, rng = made(seed, classes)
        x, held_x, y, held_y = x[:300], x[300:], y[:300], y[300:]
        shares, held_shares = (rng.random(300) + 0.1, rng.random(100) * 5) if weighted else (None, None)
        model = scikit(classes, max_iter=90, max_depth=3, learning_rate=0.2, min_samples_leaf=20, early_stopping=True, scoring=scoring,
                       n_iter_no_change=patience, tol=tolerance)
        model.fit(x, y, sample_weight=shares, X_val=held_x, y_val=held_y, sample_weight_val=held_shares)
        plan = dict(BOOSTING, rounds=90, depth=3, tries=4, bins=255, rows=20, least=1e-3, rate=0.2)
        arguments = (KINDS[classes], plan, max(classes, 1), x, y, held_x, held_y, patience, tolerance, held_x, shares, held_shares)
        line, by_loss = run([until_request(*arguments, judge=judge), until_request(*arguments, judge="loss")])
        ours, bases, trees = read(line, KINDS[classes], classes, 100)
        if parted(model, trees, bases, x, y, classes, shares):
            ties += 1
            continue
        theirs = model.predict_proba(held_x) if classes else model.predict(held_x)[:, None]
        assert len(trees) == model.n_iter_
        close(ours, theirs[:, 1:] if classes == 2 else theirs, rtol=2e-5, atol=2e-5)
        stops.append(len(trees))
        others.append(len(read(by_loss, KINDS[classes], classes, 100)[2]))
    assert ties <= 3 and min(stops) < 90, "too few fits to show anything"
    if judge in ("accuracy", "area"):
        assert stops != others, "the loss says the same, so this shows nothing"


def cost_of(judge, y, shares, sums):
    """What a judge says of the held rows, straight from its definition. Less is better."""
    y, shares = np.asarray(y), np.asarray(shares)
    with np.errstate(all="ignore"):
        whole = np.sum(shares)
        if judge in ("r2", "error"):
            missed = np.sum(shares * (y - sums[:, 0]) ** 2)
            if judge == "error":
                return missed / whole
            spread = np.sum(shares * (y - np.sum(shares * y) / whole) ** 2)
            present = y[shares > 0]
            if len(present) and (present == present[0]).all():
                return -float(missed == 0)
            return missed / spread - 1
        if sums.shape[1] == 1:
            ones = 1 / (1 + np.exp(-sums[:, 0]))
            chances, guess = np.column_stack([1 - ones, ones]), (sums[:, 0] > 0).astype(int)
        else:
            chances, guess = np.exp(sums - np.logaddexp.reduce(sums, axis=1, keepdims=True)), sums.argmax(1)
        if judge == "accuracy":
            return -np.sum(shares * (guess == y)) / whole
        if judge == "log":
            return -np.sum(shares * np.log(np.clip(chances[np.arange(len(y)), y], np.finfo(float).eps, 1 - np.finfo(float).eps))) / whole
        ups, downs = y == 1, y != 1
        gap = np.subtract.outer(sums[ups, 0], sums[downs, 0])
        pairs = np.multiply.outer(shares[ups], shares[downs])
        return -np.sum(pairs * ((gap > 1e-12) + (abs(gap) <= 1e-12) / 2)) / (np.sum(shares[ups]) * np.sum(shares[downs]))


@pytest.mark.parametrize("kind, judge", [("numbers", "r2"), ("numbers", "error"), ("chances", "accuracy"), ("chances", "area"), ("chances", "log"),
                                         ("classes", "accuracy"), ("classes", "log")])
def test_stopping_by_a_score_by_its_definition(kind, judge):
    """The trees are the first ones of the fit that never stops, and as many as the score on the held rows says.

    The held rows are few, so some have just one class or weigh nothing, and the score is no number. Then no round is a gain.
    """
    rng, stopped, nans, classes = np.random.default_rng(23), 0, 0, 3 if kind == "classes" else 1
    requests, cases = [], []
    for index in range(80):
        size, held = int(rng.integers(4, 60)), int(rng.integers(1, 30))
        x = rng.integers(0, 12, size=(size + held, 3)) / 4.0
        y = rng.normal(size=size + held) if kind == "numbers" else rng.integers(0, 3 if kind == "classes" else 2, size=size + held)
        # Half of the tolerance lies between any two costs that rounding could swap.
        patience, tolerance = int(rng.integers(0, 5)), float(rng.choice([1e-9, 1e-3, 0.05]))
        plan = dict(BOOSTING, rounds=14, depth=int(rng.integers(1, 4)), tries=3, least=1e-3, rows=int(rng.integers(0, 4)), seed=index)
        shares, held_shares = weights_for(rng, size), np.array(weights_for(rng, held))
        if index % 10 == 9:
            held_shares = np.zeros(held)
        requests.append(until_request(kind, plan, classes, x[:size], y[:size], x[size:], y[size:], patience, tolerance, x[size:], shares, held_shares,
                                      threads=1 + index % 3, judge=judge))
        requests.append(boosting_request(kind, plan, classes, x[:size], y[:size], x[size:], 1, shares))
        cases.append((x[size:], y[size:], held_shares, patience, tolerance))
    lines = run(requests)
    for index, (held_x, held_y, shares, patience, tolerance) in enumerate(cases):
        _, bases, all_trees = read(lines[2 * index + 1], kind, classes, len(held_x))
        _, _, trees = read(lines[2 * index], kind, classes, len(held_x))
        sums, costs = np.tile(bases, (len(held_x), 1)), []
        for of_round in [None, *all_trees]:
            if of_round:
                sums = sums + [[plain.leaf_of(tree, row)[0] for tree in of_round] for row in held_x]
            costs.append(cost_of(judge, held_y, shares, sums))
        assert len(trees) == rounds_until(costs, patience, tolerance), (index, patience, tolerance, costs)
        stopped += len(trees) < 14
        nans += math.isnan(costs[0])
        for mine, theirs in zip(trees, all_trees):
            for one, other in zip(mine, theirs):
                same_tree(one, other)
    assert stopped > 10 and nans > 3


def losses_of(kind, y, shares, sums):
    y = np.asarray(y)
    if kind == "numbers":
        each = (y - sums[:, 0]) ** 2 / 2
    elif kind == "chances":
        each = np.logaddexp(0, sums[:, 0]) - y * sums[:, 0]
    else:
        each = np.logaddexp.reduce(sums, axis=1) - sums[np.arange(len(y)), y]
    return np.sum(shares * each) / np.sum(shares)


def rounds_until(losses, patience, tolerance):
    """`HistGradientBoosting*._should_stop`, with the losses from before the first round on."""
    for done in range(len(losses)):
        if patience and done > patience and all(not loss < losses[done - patience] - tolerance for loss in losses[done - patience + 1:done + 1]):
            return done
        if patience and done == patience and all(not loss < losses[0] - tolerance for loss in losses[1:done + 1]):
            return done
    return len(losses) - 1


@pytest.mark.parametrize("kind", ["numbers", "chances", "classes"])
def test_early_stopping_by_its_definition(kind):
    """The trees are the first ones of the fit that never stops, and as many as the loss on the held rows says."""
    rng, stopped, classes = np.random.default_rng(11), 0, 3 if kind == "classes" else 1
    requests, cases = [], []
    for index in range(60):
        size, held = int(rng.integers(4, 60)), int(rng.integers(1, 30))
        x = rng.integers(0, 12, size=(size + held, 3)) / 4.0
        y = rng.normal(size=size + held) if kind == "numbers" else rng.integers(0, 3 if kind == "classes" else 2, size=size + held)
        patience, tolerance = int(rng.integers(0, 5)), float(rng.choice([0.0, 1e-3, 0.05]))
        plan = dict(BOOSTING, rounds=14, depth=int(rng.integers(1, 4)), tries=3, least=1e-3, rows=int(rng.integers(0, 4)), seed=index)
        shares, held_shares = weights_for(rng, size), np.array(weights_for(rng, held))
        options = (kind, plan, classes, x[:size], y[:size], x[size:], y[size:])
        for times in (patience, 0):
            requests.append(until_request(*options, times, tolerance, x[size:], shares, held_shares, threads=1 + index % 3))
        requests.append(boosting_request(kind, plan, classes, x[:size], y[:size], x[size:], 1, shares))
        cases.append((x[size:], y[size:], held_shares, patience, tolerance))
    lines = run(requests)
    for index, (held_x, held_y, shares, patience, tolerance) in enumerate(cases):
        some, never, whole = lines[3 * index:3 * index + 3]
        assert never == whole
        _, bases, all_trees = read(whole, kind, classes, len(held_x))
        _, _, trees = read(some, kind, classes, len(held_x))
        sums, losses = np.tile(bases, (len(held_x), 1)), []
        for of_round in [None, *all_trees]:
            if of_round:
                sums = sums + [[plain.leaf_of(tree, row)[0] for tree in of_round] for row in held_x]
            losses.append(losses_of(kind, held_y, shares, sums))
        # Rounds in which nothing changes have the same loss to the bit, so only a real tie of rounding could differ.
        assert len(trees) == rounds_until(losses, patience, tolerance), (index, patience, tolerance, losses)
        stopped += len(trees) < 14
        for mine, theirs in zip(trees, all_trees):
            for one, other in zip(mine, theirs):
                same_tree(one, other)
    assert stopped > 10


@pytest.mark.parametrize("judge", [None, "score", "area"])
def test_early_stopping_on_odd_input(judge):
    """No held rows, NaNs, infinities, labels that no class has, and rows that are too short: an answer, and no more rounds than asked for."""
    x, y, rng = made(1, 0, size=60)
    odd = [
        (np.empty((0, 4)), []), (np.full((5, 4), math.nan), np.zeros(5)), (x[:5], [math.nan] * 5), (x[:5], [math.inf] * 5),
        (x[:16], SPECIAL), (x[:5], y[:2]), (x[:2], y[:5]),
    ]
    plan = dict(BOOSTING, rounds=9, depth=2, tries=4, least=1e-3)
    for kind, classes in (("numbers", 1), ("chances", 1), ("classes", 3)):
        answers = y if kind == "numbers" else np.digitize(y, [0.5] if kind == "chances" else [0.0, 1.0])
        requests, by = [], {"score": "r2" if kind == "numbers" else "accuracy", "area": "error" if kind == "numbers" else "area"}.get(judge)
        for tolerance in (0.0, math.nan, math.inf, -math.inf, 1e300):
            for held_x, held_y in odd:
                labels = kind == "classes" or (by and kind == "chances")
                held = np.nan_to_num(np.asarray(held_y, dtype=float), posinf=9, neginf=7) if labels else held_y
                held = np.clip(np.abs(held), 0, 9) if labels else held
                for patience in (1, 3, 2**60):
                    requests.append(until_request(kind, plan, classes, x, answers, held_x, held, patience, tolerance, x, judge=by))
        for line in run(requests):
            assert len(read(line, kind, classes, len(x))[2]) <= 9


# ---- An estimator that holds rows back by itself


def stopping_request(kind, plan, classes, x, y, points, parts=10, patience=5, tolerance=1e-7, seed=0, weights=(), judge=None):
    return " ".join([*(["stopping_by", kind, judge] if judge else ["stopping", kind]), plan_words(plan), str(classes), str(x.shape[1]), "2", str(parts), str(patience), to_word(tolerance), str(seed),
                     matrix(x), vector(weights), matrix(points), (counts if kind == "classes" else vector)(y)])


def sides_and_rest(line, size):
    words = line.split()
    return np.array(words[:size], dtype=int), words[size:]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("parts, seed", [(10, 0), (4, 7), (2, 2**32 - 1), (0, 3)])
@pytest.mark.parametrize("classes", [1, 2, 3])
def test_estimators_that_hold_rows_back(classes, parts, seed, weighted):
    """The held rows are those of `train_test_split`, or of the first `StratifiedKFold`. The rest is the fit above on both sides."""
    x, y, rng = made(5, 0 if classes == 1 else classes)
    points, weights = x[:50] + 0.5, rng.random(len(x)) if weighted else ()
    plan, count = dict(BOOSTING, rounds=60, depth=3, tries=4, bins=255, rows=5, least=1e-3), max(parts, 2)
    name = "numbers" if classes == 1 else "classes"
    sides, rest = sides_and_rest(run([stopping_request(name, plan, classes, x, y, points, parts, 4, 1e-7, seed, weights)])[0], len(x))
    if classes == 1:
        held = train_test_split(np.arange(len(x)), test_size=math.ceil(len(x) / count), random_state=seed)[1]
    else:
        held = next(StratifiedKFold(count, shuffle=True, random_state=seed).split(x, y))[1]
    is_held = np.isin(np.arange(len(x)), held)
    assert ((sides == 0) == is_held).all()
    shares = weights if weighted else np.ones(len(x))
    kind = {1: "numbers", 2: "chances", 3: "classes"}[classes]
    line = run([until_request(kind, plan, classes, x[~is_held], y[~is_held], x[is_held], y[is_held], 4, 1e-7, points, shares[~is_held], shares[is_held])])[0]
    answers, _, trees = read(line, kind, classes, len(points))
    assert len(trees) < 60
    if classes == 1:
        return same_bits(floats(" ".join(rest)), answers[:, 0])
    chances = floats(" ".join(rest[len(points):])).reshape(len(points), classes)
    same_bits(chances[:, -1], answers[:, -1])
    assert [int(word) for word in rest[:len(points)]] == ((chances[:, 1] > 0.5).astype(int) if classes == 2 else chances.argmax(1)).tolist()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("classes, judge", [(1, "r2"), (1, "error"), (1, "loss"), (2, "accuracy"), (2, "area"), (2, "log"), (2, "loss"),
                                            (3, "accuracy"), (3, "area"), (3, "log"), (3, "loss")])
def test_judged_estimators_that_hold_rows_back(classes, judge, weighted):
    """They hold back the same rows as without a judge, and answer as the fit above on both sides. The judge `loss` changes nothing."""
    x, y, rng = made(5, 0 if classes == 1 else classes)
    points, weights = x[:50] + 0.5, rng.random(len(x)) if weighted else ()
    plan, name = dict(BOOSTING, rounds=60, depth=3, tries=4, bins=255, rows=5, least=1e-3), "numbers" if classes == 1 else "classes"
    arguments = (name, plan, classes, x, y, points, 4, 4, 1e-7, 3, weights)
    line, before = run([stopping_request(*arguments, judge=judge), stopping_request(*arguments)])
    if judge in ("loss", "accuracy"):
        assert (line == before) == (judge == "loss")
    sides, rest = sides_and_rest(line, len(x))
    assert (sides == sides_and_rest(before, len(x))[0]).all()
    is_held, shares = sides == 0, weights if weighted else np.ones(len(x))
    kind = {1: "numbers", 2: "chances", 3: "classes"}[classes]
    found = run([until_request(kind, plan, classes, x[~is_held], y[~is_held], x[is_held], y[is_held], 4, 1e-7, points, shares[~is_held], shares[is_held],
                               judge=judge)])[0]
    answers, _, trees = read(found, kind, classes, len(points))
    assert len(trees) < 60
    if classes == 1:
        return same_bits(floats(" ".join(rest)), answers[:, 0])
    chances = floats(" ".join(rest[len(points):])).reshape(len(points), classes)
    same_bits(chances[:, -1], answers[:, -1])


@pytest.mark.parametrize("name, load, classes", [("diabetes", load_diabetes, 1), ("cancer", load_breast_cancer, 2), ("wine", load_wine, 3)])
def test_as_good_as_scikit_learn_with_early_stopping(name, load, classes):
    x, y = load(return_X_y=True)
    ours, theirs = [], []
    for seed in range(6):
        train, test, seen, truth = train_test_split(x, y, test_size=0.3, random_state=seed)
        plan = dict(BOOSTING, rounds=300, depth=3, tries=x.shape[1], bins=255, rows=20, least=1e-3, rate=0.1)
        _, rest = sides_and_rest(run([stopping_request("numbers" if classes == 1 else "classes", plan, classes, train, seen, test, seed=seed)])[0], len(train))
        model = scikit(classes > 1 and classes, max_iter=300, max_depth=3, early_stopping=True, n_iter_no_change=5, random_state=seed).fit(train, seen)
        if classes == 1:
            guesses = floats(" ".join(rest)), model.predict(test)
            scores = [1 - np.mean((truth - guess) ** 2) / np.var(truth) for guess in guesses]
        else:
            scores = [np.mean(truth == np.array(rest[:len(test)], dtype=int)), model.score(test, truth)]
        ours.append(scores[0])
        theirs.append(scores[1])
    print(name, np.mean(ours), np.mean(theirs))
    assert np.mean(ours) > np.mean(theirs) - 0.04


def test_no_model_without_rows_on_both_sides():
    plan = dict(BOOSTING, rounds=5, tries=2)
    x, y = np.arange(12.0).reshape(6, 2), np.arange(6.0)
    unusable = [[1.0] * 5, [1.0] * 7, [-1.0] + [1.0] * 5, [math.nan] + [1.0] * 5, [0.0] * 6, [math.inf] + [1.0] * 5, [1e308] * 6]
    for kind, classes, answers in (("numbers", 1, y), ("classes", 2, y % 2), ("classes", 3, y % 3)):
        fine, *lines = run([stopping_request(kind, plan, classes, x, answers, x, 2)] +
                           [stopping_request(kind, plan, classes, x, answers, x, 2, weights=weights) for weights in unusable])
        assert "none" not in fine
        assert all(line.endswith(" none") for line in lines)
        # All the weight on one side.
        held = sides_and_rest(fine, 6)[0] == 0
        for side in (held, ~held):
            assert run([stopping_request(kind, plan, classes, x, answers, x, 2, weights=side.astype(float))])[0].endswith(" none")
        # One row, or none, can't be on both sides.
        for size in (0, 1):
            assert run([stopping_request(kind, plan, classes, x[:size], answers[:size], x, 2)])[0].endswith("none")


# ---- The least number of rows in a leaf


def leaf_sizes(tree, x):
    if not isinstance(tree, tuple):
        return [len(x)]
    low = x[:, tree[0]] <= tree[1]
    return leaf_sizes(tree[2], x[low]) + leaf_sizes(tree[3], x[~low])


@pytest.mark.parametrize("kind", ["none", "ordinary", "zeros", "wide"])
@pytest.mark.parametrize("rows", [1, 5, 20, 70, 199, 200, 201])
@pytest.mark.parametrize("classes", [0, 2, 3])
def test_least_rows_against_scikit_learn(classes, rows, kind):
    """`min_samples_leaf` counts the rows, whatever they weigh, and even those that weigh nothing."""
    x, y, rng = made(3, classes, noise=0.2)
    weights = {"none": None, "ordinary": rng.random(len(x)) + 0.1, "zeros": rng.integers(0, 3, size=len(x)).astype(float),
               "wide": 10.0 ** rng.uniform(-2, 2, size=len(x))}[kind]
    model = scikit(classes, max_iter=5, max_depth=3, learning_rate=0.3, min_samples_leaf=rows, early_stopping=False).fit(x, y, sample_weight=weights)
    plan = dict(BOOSTING, rounds=5, depth=3, tries=4, bins=255, rows=rows, least=1e-3)
    line = run([boosting_request(KINDS[classes], plan, max(classes, 1), x, y, x, 2, weights)])[0]
    ours, bases, rounds = read(line, KINDS[classes], classes, len(x))
    sizes = [leaf_sizes(tree, x) for trees in rounds for tree in trees]
    assert min(map(min, sizes)) >= min(rows, len(x))
    if rows > 200:
        assert all(len(size) == 1 for size in sizes)
    if parted(model, rounds, bases, x, y, classes, weights):
        # Whole numbers as weights, or none, are what makes two cuts exactly as good.
        assert kind in ("none", "zeros") or rows < 20
        return
    theirs = model.predict_proba(x) if classes else model.predict(x)[:, None]
    close(ours, theirs[:, 1:] if classes == 2 else theirs, rtol=1e-5, atol=1e-5)


def test_least_rows_with_great_and_tiny_weights():
    """The count shares its word with the weights, so the greatest weights must not spill into it."""
    x, _, rng = made(4, 0)
    for scale in (1e-300, 1e-9, 1.0, 1e9, 1e300):
        for weights in (np.full(len(x), scale), scale * 10.0 ** rng.uniform(-6, 0, size=len(x)), np.where(np.arange(len(x)) == 7, scale, scale * 1e-12)):
            for rows in (2, 33, 200):
                plan = dict(BOOSTING, rounds=2, depth=6, tries=4, bins=255, rows=rows, least=0.0)
                line = run([boosting_request("numbers", plan, 1, x, rng.normal(size=len(x)), x, 1, weights)])[0]
                for (tree,) in read(line, "numbers", 1, len(x))[2]:
                    assert min(leaf_sizes(tree, x)) >= rows


# ---- Weights in cross-validation


def study_request(name, settings, others, x, answers, folds, weights, classes, both=False):
    labels, targets = (answers, []) if classes > 1 else ([], answers)
    return " ".join(["study_by_weight" if both else "weighted_study", name, counts(settings), vector(others), str(x.shape[1]), str(max(folds) + 1), counts(folds), matrix(x), matrix(x[:40]),
                     counts(labels), vector(targets), vector(weights)])


STUDIES = [
    ("ridge", 1, [], [1.0, 0.1, 300.0], "r2", lambda alpha: Ridge(alpha=alpha, solver="svd"), "alpha"),
    ("ridge-scaled", 1, [], [1.0, 0.1, 300.0], "neg_mean_squared_error", lambda alpha: make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="svd")), "ridge__alpha"),
    ("bayes", 2, [2], [1e-9, 1e-3, 1.0], "accuracy", lambda smoothing: GaussianNB(var_smoothing=smoothing), "var_smoothing"),
    ("logistic", 2, [2], [1.0, 1e-3, 30.0], "accuracy", lambda c: make_pipeline(StandardScaler(), LogisticRegression(C=c, tol=1e-10, max_iter=5000)), "logisticregression__C"),
    ("boosting", 2, [2, 12, 2, 20], [0.1, 0.4], "accuracy",
     lambda rate: HistGradientBoostingClassifier(max_iter=12, max_depth=2, max_leaf_nodes=None, min_samples_leaf=20, learning_rate=rate, early_stopping=False), "learning_rate"),
]


@pytest.mark.parametrize("name, classes, settings, others, score, model, setting", STUDIES, ids=[study[0] for study in STUDIES])
def test_weights_in_cross_validation(name, classes, settings, others, score, model, setting):
    """Each fold's model learns with its rows' weights, and its scores have none, as with `cross_val_score(params=...)`.

    `GridSearchCV` does so too for the weights of a pipeline's step. But it weighs the scores as well if it gets a plain
    `sample_weight`, so there the means come from `cross_val_score`.
    """
    x, y = (load_diabetes if classes == 1 else load_breast_cancer)(return_X_y=True)
    rng = np.random.default_rng(2)
    if name == "boosting":
        # Few levels, so that both have the same bins.
        x = np.array([np.unique(column.round(2), return_inverse=True)[1] // 4 for column in x.T], dtype=float).T[:, :6]
    folds, weights = rng.integers(0, 4, size=len(x)), rng.random(len(x)) * np.where(y > np.median(y), 4, 1)
    words = run([study_request(name, settings, others, x, y, folds, weights, classes)])[0].split()
    split, one = PredefinedSplit(folds), model(others[0])
    step = {"ridge-scaled": "ridge__", "logistic": "logisticregression__"}.get(name, "")
    params = {step + "sample_weight": weights}
    tight = 1e-6 if name != "boosting" else 1e-9
    theirs = cross_val_score(one, x, y, cv=split, scoring=score, params=params)
    sign = -1 if score.startswith("neg") and floats(words[0])[0] > 0 else 1
    close(floats(" ".join(words[:4])), sign * theirs, rtol=tight, atol=tight)
    unweighted = cross_val_score(one, x, y, cv=split, scoring=score)
    assert not np.allclose(theirs, unweighted, rtol=1e-6), "the weights change nothing, so this shows nothing"
    means = [cross_val_score(model(other), x, y, cv=split, scoring=score, params=params).mean() for other in others]
    best = model(others[int(np.argmax(means))]).fit(x, y, **params)
    if step:
        search = GridSearchCV(one, {setting: others}, cv=split, scoring=score).fit(x, y, **params)
        close(means, search.cv_results_["mean_test_score"])
        assert search.best_index_ == np.argmax(means)
    assert int(words[4]) == np.argmax(means)
    close(floats(" ".join(words[5:5 + len(others)])), sign * np.array(means), rtol=tight, atol=tight)
    answers, rest = words[5 + len(others):45 + len(others)], words[45 + len(others):]
    if classes == 1:
        assert not rest
        return close(floats(" ".join(answers)), best.predict(x[:40]), rtol=1e-6)
    assert [int(word) for word in answers] == best.predict(x[:40]).tolist()
    for place, measure in enumerate(("roc_auc", "neg_log_loss")):
        chances = cross_val_score(one, x, y, cv=split, scoring=measure, params=params)
        close(floats(" ".join(rest[4 * place:4 * place + 4])), np.abs(chances), rtol=1e-5 if name != "boosting" else 1e-4)


@pytest.mark.parametrize("name, classes, settings, others, score, model, setting", STUDIES, ids=[study[0] for study in STUDIES])
def test_weighted_scores_in_a_search(name, classes, settings, others, score, model, setting):
    """The rows' weights count for the models and for the scores, as if both ask for `sample_weight` in scikit-learn."""
    x, y = (load_diabetes if classes == 1 else load_breast_cancer)(return_X_y=True)
    rng = np.random.default_rng(4)
    if name == "boosting":
        x = np.array([np.unique(column.round(2), return_inverse=True)[1] // 4 for column in x.T], dtype=float).T[:, :6]
    folds, weights = rng.integers(0, 4, size=len(x)), rng.random(len(x)) * np.where(y > np.median(y), 4, 1)
    words, before = [line.split() for line in run([study_request(name, settings, others, x, y, folds, weights, classes, both) for both in (True, False)])]
    split, sign, tight = PredefinedSplit(folds), -1 if score.startswith("neg") else 1, 1e-6 if name != "boosting" else 1e-9
    with config_context(enable_metadata_routing=True):
        one = model(others[0])
        (one[-1] if hasattr(one, "steps") else one).set_fit_request(sample_weight=True)
        # What a pipeline's last step scores by isn't asked for here, and the scaler learns from all rows alike.
        if hasattr(one, "steps"):
            one[0].set_fit_request(sample_weight=False)

        def asking(measure):
            return get_scorer(measure).set_score_request(sample_weight=True)

        theirs = cross_val_score(one, x, y, cv=split, scoring=asking(score), params={"sample_weight": weights})
        search = GridSearchCV(one, {setting: others}, cv=split, scoring=asking(score)).fit(x, y, sample_weight=weights)
        more = {"ridge": ["neg_mean_absolute_error"], "bayes": ["balanced_accuracy", "f1_macro"]}.get(name, [])
        for measure in more:
            scores = cross_val_score(one, x, y, cv=split, scoring=asking(measure), params={"sample_weight": weights})
            close(floats(" ".join(words[:4])), np.abs(scores), rtol=tight)
            words = words[4:]
        chances = [cross_val_score(one, x, y, cv=split, scoring=asking(measure), params={"sample_weight": weights})
                   for measure in (("roc_auc", "neg_log_loss") if classes == 2 else ())]
    close(floats(" ".join(words[:4])), sign * theirs, rtol=tight, atol=tight)
    assert not np.allclose(floats(" ".join(words[:4])), floats(" ".join(before[:4])), rtol=1e-6), "the weights change nothing, so this shows nothing"
    assert int(words[4]) == search.best_index_
    close(floats(" ".join(words[5:5 + len(others)])), sign * search.cv_results_["mean_test_score"], rtol=tight, atol=tight)
    answers, rest = words[5 + len(others):45 + len(others)], words[45 + len(others):]
    if classes == 1:
        assert not rest
        return close(floats(" ".join(answers)), search.predict(x[:40]), rtol=1e-6)
    assert [int(word) for word in answers] == search.predict(x[:40]).tolist()
    for place, scores in enumerate(chances):
        close(floats(" ".join(rest[4 * place:4 * place + 4])), np.abs(scores), rtol=1e-5 if name != "boosting" else 1e-4)


def test_the_weights_can_change_the_best_candidate():
    """A group of rows that only a strong model gets right decides, if it weighs enough for the scores."""
    rng = np.random.default_rng(8)
    x = rng.normal(size=(300, 2))
    y = np.where(np.arange(300) % 5 == 0, 5 * x[:, 0], -x[:, 0]) + rng.normal(size=300) / 10
    x[:, 1] = np.arange(300) % 5 == 0
    folds, weights = np.arange(300) // 5 % 4, np.where(x[:, 1] == 1, 6.0, 1.0)
    alphas = [1e-3, 30.0, 300.0, 3000.0]
    found = []
    for both in (False, True):
        words = run([study_request("ridge", [], alphas, x, y, folds, weights, 1, both)])[0].split()[4 if both else 0:]
        means = floats(" ".join(words[5:9]))
        by_hand = []
        for alpha in alphas:
            scores = []
            for fold in range(4):
                own, others = folds == fold, folds != fold
                guess = Ridge(alpha=alpha, solver="svd").fit(x[others], y[others], sample_weight=weights[others]).predict(x[own])
                scores.append(r2_score(y[own], guess, sample_weight=weights[own] if both else None))
            by_hand.append(np.mean(scores))
        close(means, by_hand, rtol=1e-6, atol=1e-8)
        assert int(words[4]) == np.argmax(by_hand)
        found.append(int(words[4]))
    assert found[0] != found[1]


def test_weights_that_leave_a_score_empty():
    """A fold whose rows weigh nothing has no score by weight, and a bad weight there spoils that score but no model."""
    x, y = load_breast_cancer(return_X_y=True)
    folds = np.arange(len(x)) % 3
    fine = run([study_request("bayes", [2], [1e-9, 1.0], x, y, folds, np.ones(len(x)), 2, both) for both in (True, False)])
    by_weight, without = fine[0].split()[6:], fine[1].split()
    assert by_weight[:3] == without[:3] and by_weight[3] == without[3], "equal weights are no weights"
    close(floats(" ".join(by_weight[-6:])), floats(" ".join(without[-6:])), rtol=1e-14)
    words = run([study_request("bayes", [2], [1e-9, 1.0], x, y, folds, np.where(folds == 1, 0.0, 1.0), 2, True)])[0].split()[6:]
    assert [math.isnan(value) for value in floats(" ".join(words[:3]))] == [False, True, False]
    assert words[3] == "0" and np.isnan(floats(" ".join(words[4:6]))).all() and words[6] != "none"
    for bad in (math.nan, math.inf):
        weights = np.ones(len(x))
        weights[1] = bad
        words = run([study_request("bayes", [2], [1e-9], x, y, folds, weights, 2, True)])[0].split()[6:]
        assert words[0] == words[2] == "none" and math.isnan(of_word(words[1])) and math.isnan(of_word(words[4])) and words[5] == "none"
    for weights in (np.ones(len(x) - 1), np.ones(len(x) + 1), []):
        words = run([study_request("bayes", [2], [1e-9], x, y, folds, weights, 2, True)])[0].split()[6:]
        assert words[:3] == ["none"] * 3 and words[5] == "none"


def test_unusable_weights_in_cross_validation():
    """A bad weight spoils the folds that learn from its row, and not the one that holds it back."""
    x, y = load_breast_cancer(return_X_y=True)
    folds = np.arange(len(x)) % 3
    ones = np.ones(len(x))
    fine = run([study_request("bayes", [2], [1e-9], x, y, folds, ones, 2)])[0].split()
    for bad in (-1.0, math.nan, math.inf):
        weights = ones.copy()
        weights[1] = bad
        words = run([study_request("bayes", [2], [1e-9], x, y, folds, weights, 2)])[0].split()
        assert [word == "none" for word in words[:3]] == [True, False, True] and words[1] == fine[1]
        # The mean over folds is no number then, and no model learns from all rows.
        assert math.isnan(of_word(words[4])) and words[5] == "none"
    for weights in (ones[1:], np.append(ones, 1.0), []):
        words = run([study_request("bayes", [2], [1e-9], x, y, folds, weights, 2)])[0].split()
        assert words[:3] == ["none"] * 3 and words[5] == "none"
