"""Pipelines that go from texts to classes against scikit-learn's: their scores in a cross-validation, a search over their
settings, their chances and their answers. Every model is packed and unpacked before it answers."""

import warnings

import numpy as np
import pytest
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline

from harness import close, counts, matrix, of_word, run, to_word, vector
from spots import documentation, manuals, texts, wordy
from test_words import ALL, reading


def number(word):
    return None if word == "none" else of_word(word)


def area_range(truth, chances, near):
    """The least and the greatest area under the curve if pairs of chances this near to each other may be in any order. Near
    1 the chances of two rows often differ in the last bit only, so rounding decides which one is greater."""
    gaps = chances[truth][:, None] - chances[~truth][None, :]
    sure, open_ = np.mean(gaps > near), np.mean(abs(gaps) <= near)
    return sure, sure + open_


class Study:
    """What `text_study` says without weights."""

    def __init__(self, line, count, classes, height, candidates):
        words = line.split()

        def take(size, one=number):
            nonlocal words
            now, words = words[:size], words[size:]
            return [one(word) for word in now]

        self.scores, self.guess = take(count), take(height, int)
        self.areas, self.losses = take(count), take(count)
        self.chances = np.array(take(height * classes)).reshape(height, classes)
        self.best, self.means, self.best_guess = take(1, int)[0], take(candidates), take(height, int)
        assert not words


class WeightedStudy:
    def __init__(self, line, count, classes, height, candidates):
        words = line.split()
        assert len(words) == 3 * count + 1 + candidates + height
        self.scores, self.best = [number(word) for word in words[:count]], int(words[count])
        self.means = [number(word) for word in words[count + 1 :][:candidates]]
        self.guess = [int(word) for word in words[count + 1 + candidates :][:height]]
        self.areas, self.losses = np.array([number(word) for word in words[-2 * count :]]).reshape(2, count)


def ask(name, train, labels, points, folds, numbers, weigh=True, threads=2, least_texts=1, most_texts=ALL, most_words=ALL,
        weights=None, tolerance=1e-9, **how):
    count, classes = int(folds.max()) + 1, int(labels.max()) + 1
    line = (
        f"text_study {name} {int(weigh)} {threads} {reading(**how)} {least_texts} {most_texts} {most_words} {classes} {to_word(tolerance)} "
        f"{vector(numbers)} {count} {counts(folds)} {texts(train)} {texts(points)} {counts(labels)} {vector(weights if weights is not None else ())}"
    )
    make = Study if weights is None else WeightedStudy
    return make(run([line])[0], count, classes, len(points), len(numbers))


def model(name, value, weigh=True, least_texts=1, **how):
    counting = CountVectorizer(stop_words=how.get("stops"), ngram_range=(how.get("shortest", 1), how.get("longest", 1)), min_df=least_texts)
    ends = {"bayes": lambda: MultinomialNB(alpha=value), "complement": lambda: ComplementNB(alpha=value)}
    logistic = lambda: LogisticRegression(C=value, tol=1e-9, max_iter=100_000, class_weight="balanced" if name == "balanced" else None)
    return make_pipeline(counting, *([TfidfTransformer()] if weigh else []), ends.get(name, logistic)())


def folded(labels, count, seed=0):
    folds, splitter = np.zeros(len(labels), dtype=int), StratifiedKFold(count, shuffle=True, random_state=seed)
    for fold, (_, held) in enumerate(splitter.split(labels, labels)):
        folds[held] = fold
    return folds


def splits(folds):
    return [(np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)) for fold in range(folds.max() + 1)]


def check(name, train, labels, points, numbers, count=4, weights=None, slack=0, **how):
    """Scores may differ by `slack` answers for a fold, for the models that both sides only solve up to a tolerance."""
    train, folds = np.array(train, dtype=object), folded(labels, count)
    mine = ask(name, train, labels, points, folds, numbers, weights=weights, **how)
    how = {key: value for key, value in how.items() if key != "threads"}
    allowed = slack / min(np.bincount(folds)) + 1e-12
    first = model(name, numbers[0], **how)
    step = first.steps[-1][0]
    params = {} if weights is None else {f"{step}__sample_weight": weights}
    scores = cross_val_score(first, train, labels, cv=splits(folds), params=params)
    close(mine.scores, scores, rtol=0, atol=allowed)
    losses, areas = [], []
    for others, held in splits(folds):
        fitted = model(name, numbers[0], **how).fit(train[others], labels[others], **{key: value[others] for key, value in params.items()})
        chances = fitted.predict_proba(train[held])
        losses.append(log_loss(labels[held], chances, labels=np.arange(labels.max() + 1)))
        areas.append(area_range(labels[held] == 1, chances[:, 1], 1e-5 if slack else 1e-9))
    close(mine.losses, losses, rtol=1e-5 if slack else 1e-9)
    assert all(least - 1e-12 <= area <= most + 1e-12 for area, (least, most) in zip(mine.areas, areas))
    # Without weights for rare words, naive Bayes is nearly certain of many texts. Otherwise there are hardly any such pairs.
    assert not how.get("weigh", True) or max(most - least for least, most in areas) < 0.01
    grid = {f"{step}__{'alpha' if 'NB' in type(first[-1]).__name__ else 'C'}": list(numbers)}
    found = GridSearchCV(first, grid, cv=splits(folds)).fit(train, labels, **params)
    close(mine.means, found.cv_results_["mean_test_score"], rtol=0, atol=allowed)
    if not slack:
        assert mine.best == found.best_index_
    guess = found.predict(points) if weights is not None or mine.best == found.best_index_ else None
    if guess is not None:
        assert np.mean(guess != (mine.guess if weights is not None else mine.best_guess)) <= (0.01 if slack else 0)
    if weights is None:
        theirs = first.fit(train, labels)
        close(mine.chances, theirs.predict_proba(points), rtol=0, atol=1e-4 if slack else 1e-9)
        assert np.mean(theirs.predict(points) != mine.guess) <= (0.01 if slack else 0)
    return mine


def halves(items, labels, seed=0):
    order = np.random.default_rng(seed).permutation(len(items))
    items, labels, half = [items[i] for i in order], labels[order], len(items) // 2
    return items[:half], labels[:half], items[half:], labels[half:]


# ---- Real texts


@pytest.mark.parametrize("name", ["bayes", "complement"])
@pytest.mark.parametrize("weigh", [False, True])
def test_documentation_with_naive_bayes(name, weigh):
    train, labels, points, truth = halves(*documentation(150))
    mine = check(name, train, labels, points, [1.0, 0.1, 0.01, 10.0], weigh=weigh)
    assert np.mean(np.array(mine.best_guess) == truth) > 0.75


@pytest.mark.parametrize("name", ["logistic", "balanced"])
def test_documentation_with_logistic_regression(name):
    train, labels, points, truth = halves(*documentation(100))
    mine = check(name, train, labels, points, [1.0, 0.1, 10.0], count=3, slack=1)
    assert np.mean(np.array(mine.best_guess) == truth) > 0.75


def test_languages():
    items, labels = manuals()
    if len(set(labels)) < 3:
        pytest.skip("this machine has no manuals in several languages")
    _, labels = np.unique(labels, return_inverse=True)
    train, labels, points, truth = halves(items, labels)
    # `check` has compared each answer with scikit-learn's. This is well above the share of the largest class.
    mine = check("bayes", train, labels, points, [1.0, 0.1], count=3)
    assert np.mean(np.array(mine.best_guess) == truth) > 1.5 * np.bincount(truth).max() / len(truth)


def test_choices_of_the_first_step():
    """Which words count depends on the training texts of each fold, so a mistake there would show in the scores."""
    train, labels, points, _ = halves(*documentation(80), seed=3)
    for how in ({"least_texts": 3}, {"longest": 2}, {"stops": ["the", "and", "array"]}, {"least_texts": 2, "longest": 2, "shortest": 2}):
        for name in ("bayes", "complement"):
            check(name, train, labels, points, [0.5, 0.05], count=3, **how)


# ---- Made-up texts


def test_words_of_the_held_out_texts_stay_unknown():
    """Every text has a word that no other one has. If the held-out ones were in the dictionary, the chances would change."""
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 2, 60)
    train = [f"{text} only{i} {'good' if label else 'bad'}" for i, (text, label) in enumerate(zip(wordy(rng, 60, 50, 20), labels))]
    for weigh in (False, True):
        mine = check("bayes", train, labels, wordy(rng, 20, 50, 20), [1.0, 0.1], weigh=weigh)
        leaked = [model("bayes", 1.0, weigh).fit(train, labels)[0].transform([train[0]]).sum()]
        assert leaked[0] > 0 and max(mine.losses) < 1


@pytest.mark.parametrize("name", ["bayes", "complement", "logistic"])
def test_weights(name):
    """Only the last step gets the weights. The words and how rare they are come from all training texts alike."""
    rng = np.random.default_rng(6)
    train, labels, points, _ = halves(*documentation(70), seed=4)
    for weights in (rng.uniform(0.1, 3, len(train)), rng.integers(0, 3, len(train)).astype(float)):
        check(name, train, labels, points, [1.0, 0.1], count=3, weights=weights, slack=int(name == "logistic"))


def test_weights_that_are_not_usable():
    rng = np.random.default_rng(7)
    train, labels = wordy(rng, 12), np.arange(12) % 2
    folds = folded(labels, 3)
    for bad in (np.zeros(12), np.full(12, -1.0), np.full(12, np.nan), np.ones(11)):
        for name in ("bayes", "logistic", "balanced"):
            line = (
                f"text_study {name} 1 1 {reading()} 1 {ALL} {ALL} 2 {to_word(1e-6)} {vector([1.0])} 3 {counts(folds)} "
                f"{texts(train)} {texts(train[:2])} {counts(labels)} {vector(bad)}"
            )
            words = run([line])[0].split()
            # No fold has a score, the mean is a NaN, and there is no model.
            assert words[:3] == ["none"] * 3 and np.isnan(of_word(words[4])) and words[5] == "none" and set(words[6:]) == {"none"}


def test_threads_change_nothing():
    rng = np.random.default_rng(8)
    train, labels = wordy(rng, 300), rng.integers(0, 3, 300)
    folds = folded(labels, 3)
    for name in ("bayes", "logistic"):
        answers = [vars(ask(name, train, labels, train[:40], folds, [1.0, 0.1], threads=threads, tolerance=1e-7)) for threads in (1, 2, 4)]
        for other in answers[1:]:
            for key, value in answers[0].items():
                assert np.array_equal(value, other[key]), key


def test_ends():
    """Texts without words, and points with words that no training text has: only the sizes of the classes speak then."""
    labels = np.array([0, 1, 1, 0, 1, 1, 0, 1, 1])
    folds = folded(labels, 3)
    for train in ([""] * 9, ["a b"] * 9):
        mine = ask("bayes", train, labels, ["", "some words"], folds, [1.0])
        close(mine.chances, np.tile([1 / 3, 2 / 3], (2, 1)))
        assert mine.guess == [1, 1] and mine.scores == [2 / 3] * 3
    train = ["red wine", "blue sea", "blue sky", "red rose", "blue", "sea", "red", "sky", "deep blue sea"]
    mine = ask("bayes", train, labels, ["", "green grass"], folds, [1.0])
    close(mine.chances, np.tile([1 / 3, 2 / 3], (2, 1)))


# ---- Clusterings behind one interface


def test_groups():
    rng = np.random.default_rng(9)
    rows = np.concatenate([rng.normal(center, 0.3, (40, 3)) for center in (0, 3, 6)] + [rng.uniform(-3, 9, (10, 3))])
    requests, expected = [], []
    for least in (3, 5):
        requests.append(f"groups density 2 {least} {to_word(0.7)} {matrix(rows)}")
        expected.append(DBSCAN(eps=0.7, min_samples=least).fit(rows).labels_)
    for i, linkage in enumerate(("ward", "average", "complete", "single")):
        for count in (1, 3, 7):
            requests.append(f"groups {count} 2 {i} {to_word(0.0)} {matrix(rows)}")
            expected.append(AgglomerativeClustering(count, linkage=linkage).fit(rows).labels_)
        requests.append(f"groups limit 1 {i} {to_word(1.5)} {matrix(rows)}")
        expected.append(AgglomerativeClustering(None, linkage=linkage, distance_threshold=1.5).fit(rows).labels_)
    for line, theirs in zip(run(requests), expected):
        mine = [-1 if word == "-" else int(word) for word in line.split()]
        # The same groups, whatever their numbers are, and noise is noise.
        pairs = set(zip(mine, theirs.tolist()))
        assert len(pairs) == len(set(mine)) == len(set(theirs.tolist()))
        assert all((a == -1) == (b == -1) for a, b in pairs)
