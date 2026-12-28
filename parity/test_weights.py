"""Weights of samples and classes, against scikit-learn's `sample_weight` and `class_weight`, and against repeated rows."""

import math
import warnings

import numpy as np
import pytest
from sklearn import metrics
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.class_weight import compute_class_weight

from harness import counts, floats, matrix, of_word, run, vector

TIGHT = 1e-12


def request(name, x, answers, points=None, rows=(), classes=1, rule="rows", listed=(), settings=(), numbers=(), scaled=False):
    """`answers` are labels if there are classes, and numbers otherwise."""
    labels, targets = (answers, []) if classes > 1 else ([], answers)
    return " ".join([
        "weighted", name, str(int(scaled)), rule, str(classes), vector(listed), vector(rows), counts(settings), vector(numbers),
        str(np.shape(x)[1]), matrix(x), counts(labels), vector(targets), matrix(x if points is None else points),
    ])


def parsed(line, size, classes):
    if classes == 1:
        return floats(line)
    words = line.split()
    return np.array(words[:size], dtype=int), np.array([of_word(word) for word in words[size:]]).reshape(size, classes)


def fitted(name, x, answers, **options):
    line = run([request(name, x, answers, **options)])[0]
    assert line != "none"
    return parsed(line, len(x if options.get("points") is None else options["points"]), options.get("classes", 1))


def weights_of(kind, size, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "ordinary": lambda: rng.random(size) * 3,
        "with zeros": lambda: rng.integers(0, 4, size=size).astype(float),
        "wide": lambda: 10.0 ** rng.uniform(-3, 3, size=size),
        "tiny": lambda: rng.random(size) * 1e-4,
        "large": lambda: rng.random(size) * 1e4,
    }[kind]()


KINDS = ["ordinary", "with zeros", "wide", "tiny", "large"]


# ---- Lines


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("alpha", [1e-3, 1.0, 100.0])
def test_ridge(kind, alpha):
    for x, y in (load_diabetes(return_X_y=True), made_numbers(1, 300, 7), made_numbers(2, 40, 90)):
        weights = weights_of(kind, len(x))
        ours = fitted("ridge", x, y, rows=weights, numbers=[alpha, 1e-14])
        theirs = Ridge(alpha=alpha, solver="svd").fit(x, y, sample_weight=weights).predict(x)
        np.testing.assert_allclose(ours, theirs, rtol=1e-6, atol=1e-6 * np.abs(y).max())


def made_numbers(seed, size, width):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(size, width)) + 3
    return x, x @ rng.normal(size=width) + rng.normal(size=size) + 10


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("share", [0.0, 0.3, 1.0])
def test_elastic_net_and_lasso(kind, share):
    for x, y in (made_numbers(1, 300, 7), made_numbers(3, 60, 40)):
        weights = weights_of(kind, len(x))
        ours = fitted("elastic", x, y, rows=weights, settings=[100000], numbers=[0.05, share, 1e-13])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = ElasticNet(alpha=0.05, l1_ratio=share, tol=1e-13, max_iter=100000).fit(x, y, sample_weight=weights).predict(x)
        np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-5)


def logistic(c, **options):
    return LogisticRegression(C=c, tol=1e-12, max_iter=20000, solver="newton-cholesky", **options)


def one_vs_rest(x, labels, weights, c, classes):
    """What `OneVsRestClassifier` does, with the weights handed on."""
    scores = np.column_stack([logistic(c).fit(x, labels == k, sample_weight=weights).predict_proba(x)[:, 1] for k in range(classes)])
    return scores / scores.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("c", [0.1, 10.0])
def test_logistic_regressions(kind, c):
    for load, classes in ((load_breast_cancer, 2), (load_wine, 3), (load_iris, 3)):
        x, labels = load(return_X_y=True)
        x, weights = StandardScaler().fit_transform(x), weights_of(kind, len(x))
        size = 1e-11 * max(1.0, c * weights.sum())
        if classes == 2:
            mine, chances = fitted("logistic", x, labels, rows=weights, classes=2, settings=[200], numbers=[c, size])
            expected = logistic(c).fit(x, labels, sample_weight=weights).predict_proba(x)
        else:
            mine, chances = fitted("multinomial", x, labels, rows=weights, classes=classes, settings=[3000], numbers=[c, size])
            expected = logistic(c).fit(x, labels, sample_weight=weights).predict_proba(x)
            _, parts = fitted("one_vs_rest", x, labels, rows=weights, classes=classes, settings=[200], numbers=[c, size])
            np.testing.assert_allclose(parts, one_vs_rest(x, labels, weights, c, classes), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(chances, expected, rtol=1e-5, atol=1e-6)
        assert (mine == expected.argmax(axis=1)).all()


# ---- Bayes


@pytest.mark.parametrize("kind", KINDS)
def test_bayes(kind):
    for load in (load_iris, load_wine, load_breast_cancer, load_digits):
        x, labels = load(return_X_y=True)
        classes, weights = labels.max() + 1, weights_of(kind, len(x))
        guess, chances = fitted("bayes", x, labels, rows=weights, classes=classes, numbers=[1e-6])
        model = GaussianNB(var_smoothing=1e-6).fit(x, labels, sample_weight=weights)
        np.testing.assert_allclose(chances, model.predict_proba(x), rtol=1e-6, atol=1e-8)
        assert (guess == model.predict(x)).all()


# ---- Trees


def few_values(seed, size=250, width=4):
    """Each column has all its values just once, so that only few cuts are equally good."""
    rng = np.random.default_rng(seed)
    x = rng.permuted(np.tile(np.arange(float(size)), (width, 1)), axis=1).T
    return rng, x, np.sin(x[:, 0] / 30) + x[:, 1] / 100 * np.cos(x[:, 2] / 50) + rng.normal(size=size) / 3


@pytest.mark.parametrize("kind", ["ordinary", "wide", "tiny", "large"])
@pytest.mark.parametrize("depth", [1, 3, 5])
def test_a_forest_of_one_whole_tree(kind, depth):
    """Without the draw and with all features, it is scikit-learn's tree."""
    for seed in range(3):
        _, x, y = few_values(seed)
        weights = weights_of(kind, len(x), seed)
        settings = [1, depth, 4, 0]
        ours = fitted("forest-mean", x, y, rows=weights, settings=settings)
        theirs = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(x, y, sample_weight=weights).predict(x)
        np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(fitted("tree-mean", x, y, rows=weights, settings=[depth, 1]), theirs, rtol=1e-9, atol=1e-9)
        labels = np.digitize(y, [0.5])
        theirs = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(x, labels, sample_weight=weights).predict_proba(x)
        for name, plan in (("forest", settings), ("tree", [depth, 1])):
            _, chances = fitted(name, x, labels, rows=weights, classes=2, settings=plan)
            np.testing.assert_allclose(chances, theirs, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("kind", ["ordinary", "large"])
@pytest.mark.parametrize("classes", [1, 2, 3])
def test_boosting(kind, classes):
    """scikit-learn has a least number of rows for each leaf, but here it is a least weight. Shallow trees meet neither."""
    _, x, y = few_values(5)
    weights = weights_of(kind, len(x)) + 0.1
    options = dict(max_iter=15, max_depth=2, max_leaf_nodes=None, learning_rate=0.1, early_stopping=False, min_samples_leaf=1)
    if classes == 1:
        ours = fitted("boosting-mean", x, y, rows=weights, settings=[15, 2, 4])
        theirs = HistGradientBoostingRegressor(**options).fit(x, y, sample_weight=weights).predict(x)
    else:
        labels = np.digitize(y, [0.5] if classes == 2 else [0.0, 1.0])
        _, ours = fitted("boosting", x, labels, rows=weights, classes=classes, settings=[15, 2, 4])
        theirs = HistGradientBoostingClassifier(**options).fit(x, labels, sample_weight=weights).predict_proba(x)
    np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-5)


# ---- What weights mean

CLASSIFIERS = [
    ("logistic", 2, [200], [1.0, 1e-12]), ("one_vs_rest", 3, [200], [1.0, 1e-12]), ("multinomial", 3, [3000], [1.0, 1e-11]),
    ("bayes", 3, [], [1e-6]), ("tree", 3, [4, 1], []), ("forest", 3, [5, 4, 2, 0], []), ("boosting", 2, [10, 3, 4], []), ("boosting", 3, [10, 3, 4], []),
]
REGRESSORS = [
    ("ridge", 1, [], [1.0, 1e-14]), ("elastic", 1, [100000], [0.05, 0.5, 1e-13]), ("forest-mean", 1, [5, 4, 2, 0], []),
    ("boosting-mean", 1, [10, 3, 4], []), ("tree-mean", 1, [4, 1], []),
]
ALL = CLASSIFIERS + REGRESSORS
NAMES = [f"{one[0]}-{one[1]}" for one in ALL]


def data_for(classes, seed=7, size=120):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 30, size=(size, 4)) / 4.0
    y = x[:, 0] - x[:, 1] * 0.5 + rng.normal(size=size)
    return x, y if classes == 1 else np.digitize(y, np.quantile(y, np.arange(1, classes) / classes))


def shown(result):
    return result if isinstance(result, np.ndarray) else result[1]


@pytest.mark.parametrize("name, classes, settings, numbers", ALL, ids=NAMES)
def test_a_weight_is_a_number_of_copies(name, classes, settings, numbers):
    x, y = data_for(classes)
    times = np.random.default_rng(8).integers(1, 4, size=len(x))
    options = dict(classes=classes, settings=settings, numbers=numbers, points=x)
    if name == "bayes":
        options["numbers"] = [0.0]  # What is added to the variances comes from all rows, whatever they weigh.
    whole = shown(fitted(name, x, y, rows=times.astype(float), **options))
    copies = shown(fitted(name, np.repeat(x, times, axis=0), np.repeat(y, times), rule="none", **options))
    np.testing.assert_allclose(whole, copies, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name, classes, settings, numbers", ALL, ids=NAMES)
def test_equal_weights_are_as_good_as_none(name, classes, settings, numbers):
    x, y = data_for(classes)
    options = dict(classes=classes, settings=settings, numbers=numbers)
    plain = shown(fitted(name, x, y, rule="none", **options))
    np.testing.assert_allclose(shown(fitted(name, x, y, rows=np.ones(len(x)), **options)), plain, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("name, classes, settings, numbers", ALL, ids=NAMES)
def test_a_row_without_weight_is_as_good_as_none(name, classes, settings, numbers):
    x, y = data_for(classes)
    weights = np.random.default_rng(9).integers(0, 3, size=len(x)).astype(float)
    # The rows that are left have all the values, so that the bins are the same without the others.
    keep = weights > 0
    x[~keep] = x[keep][: np.sum(~keep)] if np.sum(~keep) <= keep.sum() else np.resize(x[keep], (np.sum(~keep), 4))
    options = dict(classes=classes, settings=settings, numbers=[0.0] if name == "bayes" else numbers, points=x)
    whole = shown(fitted(name, x, y, rows=weights, **options))
    fewer = shown(fitted(name, x[keep], y[keep], rows=weights[keep], **options))
    np.testing.assert_allclose(whole, fewer, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name, classes, settings, numbers", ALL, ids=NAMES)
def test_unusable_weights_are_refused(name, classes, settings, numbers):
    x, y = data_for(classes, size=12)
    good = [1.0] * 12
    bad = [[], good[:-1], good + [1.0], [0.0] * 12, [-0.0] * 12, good[:-1] + [-1e-300], good[:-1] + [math.nan], good[:-1] + [math.inf],
           [-1.0] * 12, [1.7e308] * 12]
    fine = [good, [5e-324] + good[1:], [0.0] * 11 + [1.0], [-0.0] + good[1:]]
    options = dict(classes=classes, settings=settings, numbers=numbers)
    lines = run([request(name, x, y, rows=weights, **options) for weights in bad + fine])
    assert all(line == "none" for line in lines[: len(bad)])
    assert all(line != "none" for line in lines[len(bad):-3])
    if classes > 1:
        # What a rule makes of bad weights must not look like good ones, such as -1 times a class's weight of -1.
        listed = [-1.0] + [1.0] * (classes - 1)
        through = run([request(name, x, y, rows=weights, rule=rule, listed=[-1.0] * classes if rule == "listed-rows" else [], **options)
                       for weights in bad for rule in ("balanced-rows", "listed-rows")] + [request(name, x, y, rule="listed", listed=listed, **options)])
        assert through == ["none"] * len(through)
    checks = run([f"usable 12 {vector(weights)}" for weights in bad + fine])
    assert checks == ["false"] * len(bad) + ["true"] * len(fine)


# ---- Weights of classes


def test_balanced_weights():
    rng, requests, expected = np.random.default_rng(11), [], []
    for _ in range(200):
        classes = int(rng.integers(1, 7))
        labels = rng.integers(0, classes, size=rng.integers(1, 60))
        weights, there = np.zeros(classes), np.unique(labels)
        weights[there] = compute_class_weight("balanced", classes=there, y=labels)
        requests.append(f"class_weights {classes} {counts(labels)}")
        expected.append(weights)
    for line, weights in zip(run(requests), expected):
        np.testing.assert_allclose(floats(line), weights, rtol=1e-15)
    assert run(["class_weights 3 0", "class_weights 0 2 1 1"]) == [" ".join(["0"] * 3), ""] or floats(run(["class_weights 3 0"])[0]).tolist() == [0.0] * 3


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("rule", ["balanced", "listed", "balanced-rows", "listed-rows"])
def test_class_weights(rule, scaled):
    """scikit-learn multiplies the weight of a row with that of its class, which it takes from the labels alone."""
    for load, name in ((load_breast_cancer, "logistic"), (load_wine, "multinomial"), (load_iris, "multinomial")):
        x, labels = load(return_X_y=True)
        keep = np.random.default_rng(1).random(len(x)) < np.array([0.3, 0.9, 0.6])[labels]
        x, labels, classes = x[keep], labels[keep], labels.max() + 1
        x = x if scaled else StandardScaler().fit_transform(x)
        listed = [0.5, 2.0, 1.25][:classes]
        rows = weights_of("ordinary", len(x)) if rule.endswith("rows") else None
        options = dict(rule=rule, listed=listed, rows=[] if rows is None else rows, scaled=scaled, classes=classes)
        if name == "multinomial" and scaled:
            continue
        guess, chances = fitted(name, x, labels, settings=[3000], numbers=[0.5, 1e-9], **options)
        line = logistic(0.5, class_weight="balanced" if rule.startswith("balanced") else dict(enumerate(listed)))
        model = make_pipeline(StandardScaler(), line) if scaled else make_pipeline(line)
        model.fit(x, labels, logisticregression__sample_weight=rows)
        np.testing.assert_allclose(chances, model.predict_proba(x), rtol=1e-6, atol=1e-7)
        assert (guess == model.predict(x)).all()


def test_class_weights_on_trees():
    _, x, y = few_values(3)
    labels = np.digitize(y, [0.0, 1.4])
    theirs = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(x, labels).predict_proba(x)
    for name, settings in (("forest", [1, 3, 4, 0]), ("tree", [3, 1])):
        _, chances = fitted(name, x, labels, rule="balanced", classes=3, settings=settings)
        np.testing.assert_allclose(chances, theirs, rtol=1e-9, atol=1e-9)
    _, chances = fitted("boosting", x, labels, rule="balanced", classes=3, settings=[15, 2, 4])
    options = dict(max_iter=15, max_depth=2, max_leaf_nodes=None, early_stopping=False, min_samples_leaf=1, class_weight="balanced")
    np.testing.assert_allclose(chances, HistGradientBoostingClassifier(**options).fit(x, labels).predict_proba(x), rtol=1e-5, atol=1e-5)


def rare_labels():
    x, labels = load_breast_cancer(return_X_y=True)
    keep = np.random.default_rng(2).random(len(x)) < np.array([0.15, 1.0])[labels]
    x, labels = x[keep], labels[keep]
    folds = np.full(len(x), -1)
    for fold, (_, held) in enumerate(StratifiedKFold(4).split(x, labels)):
        folds[held] = fold
    return x, labels, folds


def studied(before, name, x, labels, folds, settings, numbers):
    line = run([" ".join(["study", before, name, counts(settings), vector(numbers), str(x.shape[1]), str(folds.max() + 1), counts(folds),
                          matrix(x), matrix(x), counts(labels), vector([])])])[0]
    return line.split()


@pytest.mark.parametrize("name, settings, numbers, model", [
    ("balanced-logistic", [100], [0.5, 1e-10], lambda: logistic(0.5, class_weight="balanced")),
    ("listed-multinomial", [3000, 2, 2], [0.5, 1e-9, 5.0, 1.0], None),
])
def test_weighted_estimators_in_pipelines_and_folds(name, settings, numbers, model):
    x, labels, folds = rare_labels()
    words = studied("standard", name, x, labels, folds, settings, numbers)
    if model is None:
        # With two classes the penalty of a softmax is another one than that of one line: half of it.
        model = lambda: logistic(1.0, class_weight={0: 5.0, 1: 1.0})
    pipe = make_pipeline(StandardScaler(), model())
    expected = cross_val_score(pipe, x, labels, cv=PredefinedSplit(folds))
    np.testing.assert_allclose([of_word(word) for word in words[:len(expected)]], expected, rtol=TIGHT)


def test_a_search_over_balanced_estimators():
    x, labels, folds = rare_labels()
    strengths = [1e-3, 1e-2, 0.1, 1.0, 10.0]
    line = run([" ".join(["search balanced", counts([]), vector(strengths), str(x.shape[1]), "4", counts(folds), matrix(x), matrix(x),
                          counts(labels), vector([])])])[0]
    pipe = make_pipeline(StandardScaler(), logistic(1.0, class_weight="balanced"))
    theirs = GridSearchCV(pipe, {"logisticregression__C": strengths}, cv=PredefinedSplit(folds)).fit(x, labels)
    found = [word for word in line.split()]
    means = theirs.cv_results_["mean_test_score"]
    assert int(found[0]) == int(np.argmax(means))
    np.testing.assert_allclose([of_word(word) for word in found[1 : 1 + len(means)]], means, rtol=1e-12)


# ---- Classes without rows


@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("name, settings, numbers", [
    ("bayes", [], [1e-9]), ("one_vs_rest", [200], [1.0, 1e-11]), ("multinomial", [3000], [1.0, 1e-10]), ("tree", [5, 1], []), ("forest", [20, 5, 2, 1], []),
    ("boosting", [30, 3, 4], []),
])
@pytest.mark.parametrize("rule", ["none", "rows", "balanced"])
def test_a_class_that_is_absent(name, settings, numbers, missing, rule):
    """As in a fold that has no row of it. It must not be answered, and the others are answered as if it weren't there."""
    x, labels = load_iris(return_X_y=True)
    keep = labels != missing
    weights = weights_of("ordinary", keep.sum()) + 0.1
    guess, chances = fitted(name, x[keep], labels[keep], rows=weights, rule=rule, classes=3, settings=settings, numbers=numbers)
    assert np.isfinite(chances).all()
    assert (guess != missing).all()
    assert np.mean(guess == labels[keep]) > 0.9
    if name == "bayes":
        assert (chances[:, missing] == 0).all()
        balanced = compute_class_weight("balanced", classes=np.unique(labels[keep]), y=labels[keep])
        used = {"none": None, "rows": weights, "balanced": balanced[(labels[keep] > min(labels[keep])).astype(int)]}[rule]
        model = GaussianNB().fit(x[keep], labels[keep], sample_weight=used)
        np.testing.assert_allclose(np.delete(chances, missing, axis=1), model.predict_proba(x[keep]), rtol=1e-6, atol=1e-10)


def test_boosting_that_is_sure():
    """After many rounds nothing is left to learn, and what the samples weigh rounds to 0. The answers have to stay numbers."""
    x = np.arange(40.0)[:, None]
    for labels, classes in ((x[:, 0] > 20, 2), (np.digitize(x[:, 0], [13, 26]), 3)):
        labels = labels.astype(int)
        guess, chances = fitted("boosting", x, labels, rule="none", classes=classes, settings=[1500, 3, 1])
        assert (guess == labels).all() and np.isfinite(chances).all()
        options = dict(max_iter=1500, max_depth=3, max_leaf_nodes=None, early_stopping=False, min_samples_leaf=1)
        theirs = HistGradientBoostingClassifier(**options).fit(x, labels).predict_proba(x)
        np.testing.assert_allclose(chances, theirs, atol=1e-6)


def test_constant_targets():
    x = np.random.default_rng(4).normal(size=(30, 3))
    for name, _, settings, numbers in REGRESSORS:
        for rule, rows in (("none", []), ("rows", weights_of("ordinary", 30))):
            ours = fitted(name, x, np.full(30, 0.1), rule=rule, rows=rows, settings=settings, numbers=numbers)
            np.testing.assert_allclose(ours, 0.1, rtol=1e-12)


def test_only_one_class():
    x = np.random.default_rng(3).normal(size=(10, 2))
    for name, classes, settings, numbers in CLASSIFIERS:
        for label in range(classes):
            guess, chances = fitted(name, x, np.full(10, label), rule="none", classes=classes, settings=settings, numbers=numbers)
            assert (guess == label).all(), (name, label, chances[0])
            assert np.isfinite(chances).all()


# ---- Scores


def classification(truth, guess, weights, scores, chances, classes):
    return " ".join(["weighted_classification", str(classes), counts(truth), counts(guess), vector(weights), vector(scores), matrix(chances)])


def test_scores_of_classes():
    rng, requests, expected = np.random.default_rng(20), [], []
    for index in range(300):
        size, classes = int(rng.integers(2, 60)), int(rng.integers(2, 6))
        truth, guess = rng.integers(0, classes, size=size), rng.integers(0, classes, size=size)
        truth[:2] = [0, 1]
        weights = weights_of(KINDS[index % 5], size, index)
        weights[:2] = 1.0
        scores = np.round(rng.normal(size=size), int(rng.integers(0, 4)))
        chances = rng.dirichlet(np.ones(classes), size=size)
        requests.append(classification(truth, guess, weights, scores, chances, classes))
        labels, keep = np.arange(classes), dict(sample_weight=weights, zero_division=0)
        cells = metrics.confusion_matrix(truth, guess, labels=labels, sample_weight=weights)
        sums = cells.sum(axis=1)
        parts = metrics.precision_recall_fscore_support(truth, guess, labels=labels, **keep)
        expected.append(np.concatenate([
            [metrics.accuracy_score(truth, guess, sample_weight=weights),
             np.mean([cells[k, k] / sums[k] for k in labels if sums[k] > 0]),
             metrics.f1_score(truth, guess, labels=labels, average="macro", **keep),
             metrics.roc_auc_score(truth == 1, scores, sample_weight=weights),
             metrics.log_loss(truth, chances, labels=labels, sample_weight=weights)],
            np.column_stack(parts[:3]).ravel(), cells.ravel(),
        ]))
    for line, want in zip(run(requests), expected):
        np.testing.assert_allclose(floats(line), want, rtol=1e-11, atol=1e-13)


def test_scores_of_numbers():
    rng, requests, expected = np.random.default_rng(21), [], []
    for index in range(300):
        size = int(rng.integers(2, 60))
        truth, guess, weights = rng.normal(size=size) * 10, rng.normal(size=size) * 10, weights_of(KINDS[index % 5], size, index)
        weights[:2] = 1.0
        if index % 9 == 0:
            truth[:] = 0.1
        if index % 18 == 0:
            guess[:] = 0.1
        requests.append(f"weighted_regression {vector(truth)} {vector(guess)} {vector(weights)}")
        keep = dict(sample_weight=weights)
        expected.append([
            metrics.mean_squared_error(truth, guess, **keep), metrics.mean_absolute_error(truth, guess, **keep),
            # A constant truth is meant to give 0 or 1. scikit-learn's own mean can miss it by a rounding, and then its score is about -1e32.
            float(index % 18 == 0) if index % 9 == 0 else metrics.r2_score(truth, guess, **keep),
        ])
    for index, (line, want) in enumerate(zip(run(requests), expected)):
        ours = floats(line)
        np.testing.assert_allclose(ours, want, rtol=1e-10, atol=1e-12, err_msg=str(index))


def test_weighted_scores_with_ones_and_with_copies():
    rng = np.random.default_rng(22)
    truth, guess, times = rng.integers(0, 3, size=80), rng.integers(0, 3, size=80), rng.integers(0, 4, size=80)
    scores, chances = np.round(rng.normal(size=80), 1), rng.dirichlet(np.ones(3), size=80)
    one, other = run([
        classification(truth, guess, times, scores, chances, 3),
        classification(*(np.repeat(part, times, axis=0) for part in (truth, guess, np.ones(80), scores, chances)), 3),
    ])
    np.testing.assert_allclose(floats(one), floats(other), rtol=1e-12)


def test_scores_of_nothing():
    """Without weight there is no score, but no crash either. Labels past the end of the classes count nowhere."""
    lines = run([
        classification([], [], [], [], np.zeros((0, 2)), 2), classification([0, 1], [0, 1], [0, 0], [0.1, 0.2], np.eye(2), 2),
        classification([0, 1, 9], [0, 7, 1], [1, 1, 1], [0.1, 0.2, 0.3], np.eye(3), 2), classification([0, 1], [0], [1.0], [0.5], np.eye(2)[:1], 2),
        classification([1, 1], [1, 1], [1, 2], [0.1, 0.2], np.eye(2), 0),
    ])
    assert np.isnan(floats(lines[0])[[0, 1, 3, 4]]).all() and np.isnan(floats(lines[1])[[0, 1, 3, 4]]).all()
    third = floats(lines[2])
    np.testing.assert_allclose(third[0], 1 / 3)
    np.testing.assert_allclose(third[-4:], [1, 0, 0, 0])
    fourth = floats(lines[3])
    assert fourth[0] == 1.0
    assert len(floats(lines[4])) == 5


# ---- Awkward data

AWKWARD = {
    "one row": lambda x: x[:1], "two rows": lambda x: x[:2], "more columns than rows": lambda x: np.hstack([x[:6]] * 5)[:, :17],
    "one column": lambda x: x[:, :1], "constant column": lambda x: np.hstack([x, np.full((len(x), 1), 0.1)]),
    "the same column twice": lambda x: np.hstack([x, x[:, :1]]), "the same rows": lambda x: np.repeat(x[:10], 6, axis=0),
    "all rows equal": lambda x: np.repeat(x[:1], 30, axis=0), "large": lambda x: x * 1e6, "small": lambda x: x * 1e-6,
    "far from 0": lambda x: x + 1e6,
}


@pytest.mark.parametrize("kind", AWKWARD)
@pytest.mark.parametrize("rule", ["none", "rows"])
def test_awkward_data_against_scikit_learn(kind, rule):
    rng = np.random.default_rng(30)
    x = AWKWARD[kind](rng.normal(size=(60, 4)))
    size, weights = len(x), rng.random(len(x)) + 0.2
    y, labels = x[:, 0] / np.abs(x[:, 0]).max() + rng.normal(size=size), np.arange(size) % 2
    keep = dict(sample_weight=None if rule == "none" else weights)
    options = dict(rule=rule, rows=[] if rule == "none" else weights)
    ours = fitted("ridge", x, y, numbers=[1.0, 1e-15], **options)
    np.testing.assert_allclose(ours, Ridge(alpha=1.0, solver="svd").fit(x, y, **keep).predict(x), rtol=1e-4, atol=1e-4)
    ours = fitted("elastic", x, y, settings=[100000], numbers=[0.01, 0.5, 1e-12], **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = ElasticNet(alpha=0.01, l1_ratio=0.5, tol=1e-12, max_iter=100000).fit(x, y, **keep).predict(x)
    np.testing.assert_allclose(ours, theirs, rtol=1e-4, atol=1e-4)
    if size > 1:
        _, chances = fitted("bayes", x, labels, classes=2, numbers=[1e-3], **options)
        np.testing.assert_allclose(chances.sum(axis=1), 1, rtol=1e-12)
        if kind != "all rows equal":  # Those have a variance of 0, so that all is up to the rounding in either library.
            np.testing.assert_allclose(chances, GaussianNB(var_smoothing=1e-3).fit(x, labels, **keep).predict_proba(x), rtol=1e-4, atol=1e-6)
        if kind not in ("large", "far from 0"):
            _, chances = fitted("logistic", x, labels, classes=2, settings=[200], numbers=[1.0, 1e-10], **options)
            np.testing.assert_allclose(chances, logistic(1.0).fit(x, labels, **keep).predict_proba(x), rtol=1e-5, atol=1e-6)
    # Equal columns and rows leave equally good cuts. What a whole tree says about its own rows is the same with any of them.
    ours = fitted("forest-mean", x, y, settings=[1, 1000, x.shape[1], 0], **options)
    theirs = DecisionTreeRegressor(random_state=0).fit(x, y, **keep).predict(x)
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9)


def broken(rng):
    """Data that scikit-learn refuses. The library has to survive all of it."""
    x = rng.normal(size=(24, 3))
    holes, ends = x.copy(), x.copy()
    holes[rng.random(x.shape) < 0.2] = np.nan
    ends[rng.random(x.shape) < 0.2] = np.inf
    yield "no rows", np.zeros((0, 3)), 0
    yield "no columns", np.zeros((24, 0)), 24
    yield "holes", holes, 24
    yield "infinities", ends, 24
    yield "all holes", np.full((24, 3), np.nan), 24
    yield "greatest", np.full((24, 3), 1.7e308) * rng.choice([-1, 1], size=(24, 3)), 24
    yield "least", np.full((24, 3), 5e-324), 24
    yield "uneven rows", [list(row[: i % 4]) + [1.0] * (i % 2) for i, row in enumerate(x)], 24
    yield "fewer answers", x, 10
    yield "more answers", x, 40


@pytest.mark.parametrize("name, classes, settings, numbers", ALL, ids=NAMES)
def test_broken_data_is_survived(name, classes, settings, numbers):
    rng, requests, kinds = np.random.default_rng(31), [], []
    small = [min(setting, 300) for setting in settings]
    for kind, x, size in broken(rng):
        width = 0 if kind == "no columns" else 3
        for past in (False, True):
            answers = rng.integers(0, classes + 5 * past, size=size) if classes > 1 else rng.choice([1.0, np.nan, np.inf, 2.0][: 4 if past else 1], size=size)
            for rule, rows in (("none", []), ("rows", np.ones(size)), ("rows", np.ones(len(x)))):
                shaped = x if isinstance(x, list) else x.tolist()
                line = " ".join([
                    "weighted", name, "0", rule, str(classes), vector([]), vector(rows), counts(small), vector(numbers), str(width), matrix(shaped),
                    counts(answers if classes > 1 else []), vector([] if classes > 1 else answers), matrix(shaped),
                ])
                requests.append(line)
                kinds.append((kind, rule, len(shaped)))
    for (kind, rule, size), line in zip(kinds, run(requests)):
        if line != "none" and classes > 1:
            words = line.split()
            assert len(words) == size * (1 + classes), (kind, rule)
            assert all(int(word) < classes for word in words[:size]), (kind, rule)
        elif line != "none":
            assert len(line.split()) == size, (kind, rule)
