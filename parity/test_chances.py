"""What each classifier says about how likely the classes are, against `predict_proba`, and the scores of that on folds."""

import warnings

import numpy as np
import pytest
from sklearn import config_context
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from harness import counts, matrix, of_word, run, vector
from test_real_data import boosted, classes


def chances(before, name, whole, others, rows, folds, labels):
    count = int(labels.max()) + 1
    line = run([" ".join(["chances", before, name, counts([count, *whole]), vector(others), str(rows.shape[1]), "5", counts(folds),
                          matrix(rows), matrix(rows), counts(labels)])])[0]
    found = np.array([of_word(word) for word in line.split()])
    return found[:5], found[5:10], found[10:].reshape(len(rows), count)


def theirs(before, model, rows, labels, folds):
    pipe = model if before == "plain" else make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        split = PredefinedSplit(folds)
        areas = cross_val_score(pipe, rows, labels, cv=split, scoring="roc_auc") if labels.max() == 1 else None
        losses = -cross_val_score(pipe, rows, labels, cv=split, scoring="neg_log_loss")
        return areas, losses, pipe.fit(rows, labels).predict_proba(rows)


MODELS = [
    ("cancer", "piped", "logistic", [], [1.0, 1e-10], lambda: LogisticRegression(tol=1e-10, max_iter=5000), 1e-6),
    ("iris", "plain", "one_vs_rest", [], [1.0, 1e-10], lambda: OneVsRestClassifier(LogisticRegression(tol=1e-10, max_iter=5000)), 1e-5),
    ("wine", "piped", "one_vs_rest", [], [0.5, 1e-10], lambda: OneVsRestClassifier(LogisticRegression(C=0.5, tol=1e-10, max_iter=5000)), 1e-5),
    ("iris", "plain", "multinomial", [1], [1.0, 1e-9], lambda: LogisticRegression(solver="newton-cholesky", tol=1e-11, max_iter=5000), 1e-6),
    ("wine", "piped", "multinomial", [3], [0.5, 1e-9], lambda: LogisticRegression(C=0.5, solver="newton-cholesky", tol=1e-11, max_iter=5000), 1e-6),
    ("cancer", "piped", "neighbors", [9], [], lambda: KNeighborsClassifier(9), 1e-12),
    ("digits", "plain", "neighbors", [5], [], lambda: KNeighborsClassifier(5), 1e-12),
    ("wine", "plain", "neighbors-close", [6], [], lambda: KNeighborsClassifier(6, weights="distance"), 1e-9),
    ("iris", "plain", "bayes", [], [1e-9], GaussianNB, 1e-7),
    ("cancer", "piped", "bayes", [], [1e-9], GaussianNB, 1e-7),
    ("wine", "piped", "tree", [2], [], lambda: DecisionTreeClassifier(max_depth=2, random_state=0), None),
]


@pytest.mark.parametrize("data,before,name,whole,others,model,near", MODELS, ids=[f"{one[0]}-{one[2]}" for one in MODELS])
def test_chances_with_one_answer(data, before, name, whole, others, model, near):
    rows, labels, folds = classes(data, holes=0.1 if before == "piped" else 0.0)
    if name.startswith("neighbors"):
        # Whole numbers lead to samples that are equally far, and of these scikit-learn takes any. This leaves none.
        rows = rows + 1e-3 * np.random.default_rng(5).random(rows.shape)
    areas, losses, ours = chances(before, name, whole, others, rows, folds, labels)
    their_areas, their_losses, expected = theirs(before, model(), rows, labels, folds)
    np.testing.assert_allclose(ours.sum(axis=1), 1, rtol=1e-12)
    if near is None:
        # Among cuts that are equally good, scikit-learn's tree chooses at random.
        assert np.mean(np.abs(ours - expected)) < 0.05
        return
    np.testing.assert_allclose(ours, expected, rtol=near, atol=near)
    np.testing.assert_allclose(losses, their_losses, rtol=near * 10)
    if their_areas is not None:
        np.testing.assert_allclose(areas, their_areas, rtol=1e-12)


@pytest.mark.parametrize("data", ["cancer", "wine", "digits"])
@pytest.mark.parametrize("name", ["forest", "extra", "boosting"])
def test_chances_of_many_trees(data, name):
    rows, labels, folds = classes(data, holes=0.05)
    if name == "forest":
        whole, model = [300, 40, int(np.sqrt(rows.shape[1]))], RandomForestClassifier(300, random_state=0, n_jobs=-1)
    elif name == "extra":
        whole, model = [300, 40, int(np.sqrt(rows.shape[1]))], ExtraTreesClassifier(300, random_state=0, n_jobs=-1)
    else:
        whole, model = [40, 3], HistGradientBoostingClassifier(max_iter=40, max_depth=3, **boosted())
    areas, losses, ours = chances("piped", name, whole, [], rows, folds, labels)
    their_areas, their_losses, expected = theirs("piped", model, rows, labels, folds)
    print(name, data, losses.mean(), their_losses.mean())
    np.testing.assert_allclose(ours.sum(axis=1), 1, rtol=1e-12)
    assert abs(losses.mean() - their_losses.mean()) < 0.1 * their_losses.mean()
    assert np.mean(np.abs(ours - expected)) < 0.03
    if their_areas is not None:
        np.testing.assert_allclose(areas.mean(), their_areas.mean(), atol=0.01)


# ---- The best settings by a score of chances


def searched(mode, name, others, x, labels, folds, weights=None, points=None):
    """For the area under the curve and for the loss: the best candidate, all mean scores, and the best one's chances."""
    count, points = int(labels.max()) + 1, x if points is None else points
    weights = np.ones(len(x)) if weights is None else weights
    line = run([" ".join([
        "chance_search", mode, name, str(count), vector(others), str(x.shape[1]), str(int(max(folds)) + 1), counts(folds),
        matrix(x), matrix(points), counts(labels), vector(weights),
    ])])[0]
    words, out = iter(line.split()), []
    for _ in range(2):
        best, means = int(next(words)), np.array([of_word(next(words)) for _ in others])
        out.append((best, means, np.array([of_word(next(words)) for _ in range(len(points) * count)]).reshape(-1, count)))
    assert next(words, None) is None
    return out


def two_classes(name, seed):
    x, labels, _ = classes(name)
    labels = (labels > labels.max() // 2).astype(int)
    x = x + np.random.default_rng(seed).normal(size=x.shape) * x.std(axis=0)  # So that no candidate is perfect.
    folds = np.zeros(len(x), dtype=int)
    for k, (_, test) in enumerate(StratifiedKFold(4, shuffle=True, random_state=seed).split(x, labels)):
        folds[test] = k
    return x, labels, folds


SEARCHES = {
    "bayes": ([1e-9, 1e-3, 0.03, 0.3, 3.0], lambda: GaussianNB(), "var_smoothing", 1e-8),
    "logistic": ([1e-3, 0.01, 0.1, 1.0, 100.0], lambda: LogisticRegression(solver="newton-cholesky", tol=1e-11, max_iter=5000), "C", 1e-6),
}


@pytest.mark.parametrize("mode", ["none", "model", "both"])
@pytest.mark.parametrize("name", SEARCHES)
@pytest.mark.parametrize("data", ["cancer", "wine", "digits"])
def test_search_by_chances(data, name, mode):
    """`GridSearchCV` with "roc_auc" and "neg_log_loss". By metadata routing, the weights reach the model, or also the score."""
    others, make, setting, near = SEARCHES[name]
    if (data, name) == ("digits", "bayes"):
        # With less smoothing, some chances are so close to 0 or 1 that only rounding tells which one is greater.
        others = [0.03, 0.1, 0.3, 1.0, 3.0]
    bests = set()
    for seed in range(3):
        x, labels, folds = two_classes(data, seed)
        weights = np.random.default_rng(seed).random(len(x)) * 3 + 0.01
        # Each class has its own weights, so that they matter.
        weights[labels == 1] **= 2
        ours = searched(mode, name, others, x, labels, folds, weights)
        for scoring, sign, (best, means, chances) in zip(("roc_auc", "neg_log_loss"), (1, -1), ours):
            with config_context(enable_metadata_routing=True):
                model, scorer, params = make(), get_scorer(scoring), {}
                if mode != "none":
                    model = model.set_fit_request(sample_weight=True)
                    scorer = scorer.set_score_request(sample_weight=mode == "both")
                    params = dict(sample_weight=weights)
                if name == "logistic":
                    # The library scales without weights.
                    model = make_pipeline(StandardScaler().set_fit_request(sample_weight=False), model)
                grid = {f"{type(make()).__name__.lower()}__{setting}" if name == "logistic" else setting: others}
                theirs = GridSearchCV(model, grid, cv=PredefinedSplit(folds), scoring=scorer).fit(x, labels, **params)
            np.testing.assert_allclose(means, sign * theirs.cv_results_["mean_test_score"], rtol=near)
            assert best == theirs.best_index_
            np.testing.assert_allclose(chances, theirs.predict_proba(x), rtol=near * 10, atol=near)
            bests.add(best)
    print(data, name, mode, bests)


def test_search_among_many_trees():
    """The areas are about as good as scikit-learn's. For the losses, a single chance of 0 would decide that."""
    x, labels, folds = two_classes("cancer", 1)
    tries = [1.0, 2.0, 3.0, 4.0]
    for (best, means, chances), is_loss in zip(searched("none", "extra", tries, x, labels, folds), (False, True)):
        assert best == (np.argmin(means) if is_loss else np.argmax(means))
        # The best one has learned from all rows, so it knows each of them.
        np.testing.assert_array_equal(chances[:, 1], labels)
        for i, few in enumerate([] if is_loss else tries):
            model = ExtraTreesClassifier(60, max_features=int(few), random_state=0)
            theirs = cross_val_score(model, x, labels, cv=PredefinedSplit(folds), scoring="roc_auc").mean()
            assert abs(means[i] - theirs) < 0.015


def test_search_with_a_fold_of_one_class():
    """There the area under the curve is a NaN, so each mean is one, and the first candidate wins as in scikit-learn."""
    x, labels, folds = two_classes("cancer", 2)
    folds[labels == 0] %= 3
    others, make, setting, _ = SEARCHES["bayes"]
    (best, means, _), (_, losses, _) = searched("none", "bayes", others, x, labels, folds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = GridSearchCV(make(), {setting: others}, cv=PredefinedSplit(folds), scoring="roc_auc").fit(x, labels)
    assert np.isnan(means).all() and np.isnan(theirs.cv_results_["mean_test_score"]).all()
    assert best == 0 == theirs.best_index_
    assert np.isfinite(losses).all()
