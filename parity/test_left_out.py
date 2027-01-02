"""What forests say of their own rows, by the trees that didn't get them: by definition, and against scikit-learn's score."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score

import histogram as plain
from harness import close, counts, matrix, of_word, run, vector
from test_extra_trees import PLAN, request
from test_forest import FOREST, forest_request, of_words, tables, tree_of


def left_request(family, kind, plan, classes, x, answers, threads, weights=None):
    whole = forest_request(kind, plan, classes, x, answers, x[:0], threads) if family == "forest" else request(kind, plan, classes, x, answers, x[:0], threads)
    settings = whole.split()[2 : 2 + 7 + 3]
    name, own = ("left-out", "") if weights is None else ("left-out-weighted", f"{vector(weights)} ")
    return f"{name} {family} {kind} {' '.join(settings)} {matrix(x)} {own}{counts(answers) if kind == 'classes' else vector(answers)}"


def leaf(tree, row):
    while isinstance(tree, tuple):
        tree = tree[2] if row[tree[0]] <= tree[1] else tree[3]
    return np.array(tree)


def read(line, kind, classes, size):
    words = iter(line.split())
    score, rows = of_word(next(words)), []
    for _ in range(size):
        if next(words) == "none":
            rows.append(None)
        elif kind == "classes":
            rows.append((int(next(words)), of_words(words, classes)))
        else:
            rows.append(of_word(next(words)))
    assert next(words, None) is None
    return score, rows


@pytest.mark.parametrize("family", ["forest", "extra"])
@pytest.mark.parametrize("kind", ["classes", "numbers"])
@pytest.mark.parametrize("weighted", [False, True])
def test_by_its_definition(kind, family, weighted):
    cases, requests, alone = [], [], 0
    for rng, index, x in tables(70 + len(kind), 120):
        classes = int(rng.integers(1, 5)) if kind == "classes" else 1
        answers = rng.integers(0, classes, size=len(x)) if kind == "classes" else np.round(rng.normal(size=len(x)) * 4) / 4
        plan = dict(FOREST if family == "forest" else PLAN, trees=int(rng.choice([0, 1, 3, 12])), seed=int(rng.integers(0, 2**32)), bootstrap=True)
        weights = None
        if weighted and len(x):
            weights = np.where(rng.random(len(x)) < 0.3, 0.0, rng.random(len(x)) ** 3 + 0.01)
            weights[0] = 1.0
        whole = forest_request if family == "forest" else request
        requests += [left_request(family, kind, plan, classes, x, answers, 1 + index % 3, weights), whole(kind, plan, classes, x, answers, x[:0], weights=weights)]
        cases.append((x, answers, classes, plan, weights))
    lines = run(requests)
    for (x, answers, classes, plan, weights), line, grown in zip(cases, lines[::2], lines[1::2]):
        words = iter(grown.split())
        base = 0.0 if kind == "classes" else of_word(next(words))
        trees = [tree_of(words, classes) for _ in range(plan["trees"])]
        times = [plain.tree_weights(np.ones(len(x)) if weights is None else weights, plan, i) if len(x) else [] for i in range(len(trees))]
        score, rows = read(line, kind, classes, len(x))
        truth, guesses = [], []
        for place, (row, ours) in enumerate(zip(x, rows)):
            heard = [leaf(tree, row) for tree, often in zip(trees, times) if often[place] == 0]
            if not heard:
                assert ours is None
                alone += 1
                continue
            mean = np.mean(heard, axis=0)
            if kind == "classes":
                close(ours[1], mean, rtol=1e-12, atol=1e-13)
                assert mean[ours[0]] >= mean.max() - 1e-12
            else:
                close(ours, base + mean[0], rtol=1e-12, atol=1e-13)
            truth.append(answers[place])
            guesses.append(ours[0] if kind == "classes" else ours)
        if kind == "classes" and truth:
            close(score, accuracy_score(truth, guesses), rtol=1e-12)
        elif len(set(truth)) > 1:
            close(score, r2_score(truth, guesses), rtol=1e-9, atol=1e-12)
    assert alone > 100


@pytest.mark.parametrize("family", ["forest", "extra"])
def test_the_score_against_scikit_learn(family):
    for load in (load_wine, load_breast_cancer):
        x, labels = load(return_X_y=True)
        tries, classes = int(np.sqrt(x.shape[1])), int(labels.max()) + 1
        plan = dict(FOREST if family == "forest" else PLAN, trees=400, depth=60, tries=tries, bins=255, bootstrap=True)
        ours, rows = read(run([left_request(family, "classes", plan, classes, x, labels, 4)])[0], "classes", classes, len(x))
        kind = RandomForestClassifier if family == "forest" else ExtraTreesClassifier
        theirs = kind(400, oob_score=True, bootstrap=True, random_state=0, n_jobs=4).fit(x, labels)
        assert None not in rows and abs(ours - theirs.oob_score_) < 0.015
    x, y = load_diabetes(return_X_y=True)
    plan = dict(FOREST if family == "forest" else PLAN, trees=400, depth=60, least=5, tries=4, bins=255, bootstrap=True)
    ours, rows = read(run([left_request(family, "numbers", plan, 1, x, y, 4)])[0], "numbers", 1, len(x))
    kind = RandomForestRegressor if family == "forest" else ExtraTreesRegressor
    theirs = kind(400, min_samples_leaf=5, max_features=4, oob_score=True, bootstrap=True, random_state=0, n_jobs=4).fit(x, y)
    assert None not in rows and abs(ours - theirs.oob_score_) < 0.02
