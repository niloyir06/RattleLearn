"""Classifiers for rows with few items against scikit-learn's, on made-up counts and on real texts."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB

from harness import close, counts, run, to_word, vector
from spots import Reader, documentation, manuals, pairs, spots


class Answer:
    def __init__(self, line, classes, width, height):
        reader = Reader(line)
        lines = reader.floats(classes, width + 1)
        self.weights, self.intercepts = lines[:, :-1], lines[:, -1]
        self.guess, self.chances = reader.counts(height), reader.floats(height, classes)
        assert not reader.rest()


def bayes(rows, labels, points, classes, alpha=1.0, rest=False, weights=(), threads=1):
    line = f"word_bayes {threads} {classes} {int(rest)} {to_word(alpha)} {rows.shape[1]} {spots(pairs(rows))} {counts(labels)} {vector(weights)} {spots(pairs(points))}"
    return Answer(run([line])[0], classes, rows.shape[1], points.shape[0])


def bag(rng, height, width, classes, share=0.2):
    """Counts whose words depend on the class, with each class there at least once."""
    labels = np.concatenate([np.arange(classes), rng.integers(0, classes, height - classes)])
    likes = rng.gamma(0.5, size=(classes, width))
    return csr_matrix(rng.poisson(share * likes[labels]).astype(float)), labels


def check_bayes(rows, labels, points, classes, **how):
    mine = bayes(rows, labels, points, classes, **how)
    make = ComplementNB if how.get("rest") else MultinomialNB
    weights = how.get("weights")
    theirs = make(alpha=how.get("alpha", 1.0)).fit(rows, labels, None if weights is None else weights)
    close(mine.weights, theirs.feature_log_prob_, rtol=1e-12, atol=1e-12)
    if not how.get("rest"):
        close(mine.intercepts, theirs.class_log_prior_, rtol=1e-12, atol=1e-13)
    heights = theirs.predict_joint_log_proba(points)
    ordered = np.sort(heights, axis=1)
    clear = ordered[:, -1] - ordered[:, -2] > 1e-9
    assert (mine.guess[clear] == theirs.predict(points)[clear]).all()
    close(mine.chances, theirs.predict_proba(points), rtol=1e-8, atol=1e-10)
    return mine


@pytest.mark.parametrize("rest", [False, True])
def test_naive_bayes(rest):
    rng = np.random.default_rng(1)
    for height, width, classes in ((2, 1, 2), (5, 3, 2), (40, 12, 3), (200, 300, 8), (300, 1000, 20)):
        rows, labels = bag(rng, height, width, classes)
        points, _ = bag(rng, 30, width, classes)
        for alpha in (1.0, 0.01, 3.5):
            check_bayes(rows, labels, points, classes, alpha=alpha, rest=rest, threads=int(rng.integers(1, 5)))
        check_bayes(rows, labels, points, classes, rest=rest, weights=rng.uniform(0.1, 3, height))


@pytest.mark.parametrize("rest", [False, True])
@pytest.mark.parametrize("source", [documentation, manuals])
def test_naive_bayes_on_real_texts(source, rest):
    items, labels = source()
    if not items:
        pytest.skip("no manuals here")
    order = np.random.default_rng(2).permutation(len(items))
    items, labels, half = [items[i] for i in order], labels[order], len(items) // 2
    for reader in (CountVectorizer(), TfidfVectorizer(sublinear_tf=True)):
        rows = reader.fit_transform(items[:half])
        points = reader.transform(items[half:])
        mine = check_bayes(rows, labels[:half], points, labels.max() + 1, rest=rest, alpha=0.1, threads=4)
        # English comments in the manuals and texts about the same things make this less than perfect for both.
        make = (ComplementNB if rest else MultinomialNB)(alpha=0.1).fit(rows, labels[:half])
        assert accuracy_score(labels[half:], mine.guess) == accuracy_score(labels[half:], make.predict(points)) > 0.7


def test_naive_bayes_on_odd_input():
    # A class without rows, rows without labels, and columns past the width don't stop it.
    rows = csr_matrix(np.array([[1.0, 0, 2], [0, 3, 0], [1, 1, 1]]))
    whole = bayes(rows[:2], [0, 2], rows, 3)
    assert np.isneginf(whole.intercepts[1]) and 1 not in whole.guess
    line = f"word_bayes 2 3 0 {to_word(1.0)} 3 {spots(pairs(rows))} {counts([0, 2])} {vector([])} {spots(pairs(rows))}"
    close(Answer(run([line])[0], 3, 3, 3).weights, whole.weights)
    wide = [[(0, 1.0), (2, 2.0), (9, 5.0)], [(1, 3.0)]]
    line = f"word_bayes 2 3 0 {to_word(1.0)} 3 {spots(wide)} {counts([0, 2])} {vector([])} {spots(wide)}"
    close(Answer(run([line])[0], 3, 3, 2).weights, whole.weights)


# ---- Logistic regression

def logistic(rows, labels, points, classes, c=1.0, tolerance=1e-8, weights=(), threads=1, rounds=100):
    line = (f"spot_logistic {threads} {classes} {rounds} {to_word(c)} {to_word(tolerance)} {rows.shape[1]} {spots(pairs(rows))} {counts(labels)} "
            f"{vector(weights)} {spots(pairs(points))}")
    answer = run([line])[0]
    return None if answer == "none" else Answer(answer, classes, rows.shape[1], points.shape[0])


def steepest(mine, rows, labels, classes, c, weights):
    """The greatest slope of scikit-learn's average loss at the fit, worked out here."""
    heights = rows @ mine.weights.T + mine.intercepts
    chances = np.exp(heights - heights.max(axis=1, keepdims=True))
    chances /= chances.sum(axis=1, keepdims=True)
    left = weights[:, None] * ((labels[:, None] == np.arange(classes)) - chances)
    # Two classes have one line there, which is twice each of ours.
    share = (c / 2 if classes == 2 else c) * weights.sum()
    return max(abs(rows.T @ left / weights.sum() - mine.weights.T / share).max(), abs(left.sum(axis=0)).max() / weights.sum())


def check_logistic(rows, labels, points, classes, c=1.0, weights=None, threads=1, rtol=1e-4):
    mine = logistic(rows, labels, points, classes, c, weights=() if weights is None else weights, threads=threads)
    assert steepest(mine, rows, labels, classes, c, np.ones(len(labels)) if weights is None else weights) < 1.1e-8
    theirs = LogisticRegression(C=c, tol=1e-9, max_iter=100_000).fit(rows, labels, weights)
    lines, starts = (2 * mine.weights[1:], 2 * mine.intercepts[1:]) if classes == 2 else (mine.weights, mine.intercepts)
    size = 1 + abs(theirs.coef_).max()
    close(lines, theirs.coef_, rtol=0, atol=rtol * size)
    # The intercepts of three or more classes can all go up together without a change.
    close(starts - starts.mean() * (classes > 2), theirs.intercept_ - theirs.intercept_.mean() * (classes > 2), rtol=0, atol=rtol * (size + abs(starts).max()))
    close(mine.chances, theirs.predict_proba(points), rtol=0, atol=10 * rtol)
    ordered = np.sort(mine.chances, axis=1)
    clear = ordered[:, -1] - ordered[:, -2] > 100 * rtol
    assert (mine.guess[clear] == theirs.predict(points)[clear]).all()
    return mine


@pytest.mark.parametrize("height,width,classes", [(12, 2, 2), (60, 5, 3), (200, 40, 2), (150, 300, 4), (300, 100, 12)])
def test_logistic(height, width, classes):
    rng = np.random.default_rng(height)
    rows, labels = bag(rng, height, width, classes)
    points, _ = bag(rng, 30, width, classes)
    for c in (0.01, 1.0, 20.0):
        check_logistic(rows, labels, points, classes, c, threads=int(rng.integers(1, 5)))
    check_logistic(rows, labels, points, classes, weights=rng.uniform(0.1, 3, height))


@pytest.mark.parametrize("source", [documentation, manuals])
def test_logistic_on_real_texts(source):
    items, labels = source()
    if not items:
        pytest.skip("no manuals here")
    order = np.random.default_rng(3).permutation(len(items))
    items, labels, half = [items[i] for i in order], labels[order], len(items) // 2
    reader = TfidfVectorizer()
    rows, points = reader.fit_transform(items[:half]), reader.transform(items[half:])
    for c in (0.1, 1.0, 100.0):
        mine = check_logistic(rows, labels[:half], points, labels.max() + 1, c, threads=4)
        theirs = LogisticRegression(C=c, tol=1e-8, max_iter=100_000).fit(rows, labels[:half]).predict(points)
        assert abs(accuracy_score(labels[half:], mine.guess) - accuracy_score(labels[half:], theirs)) < 0.01
    assert accuracy_score(labels[half:], mine.guess) > 0.75
    pair = labels[:half] < 2
    check_logistic(rows[pair], labels[:half][pair], points, 2, 10.0, threads=2)


def test_logistic_on_hard_problems():
    # Counts far from the same scale, classes that a plane separates, and hardly any penalty.
    rng = np.random.default_rng(5)
    rows, labels = bag(rng, 200, 60, 3, share=2)
    rows = rows @ csr_matrix(np.diag(10.0 ** rng.integers(-3, 3, 60)))
    for c in (1e-3, 1.0, 1e4):
        mine = logistic(rows, labels, rows, 3, c, tolerance=1e-7)
        assert steepest(mine, rows, labels, 3, c, np.ones(200)) < 1.1e-7
    apart = csr_matrix(np.array([[1.0, 0], [2, 0], [0, 1], [0, 3]]))
    for c in (1.0, 1e3, 1e6):
        mine = logistic(apart, [0, 0, 1, 1], apart, 2, c)
        assert steepest(mine, apart, np.array([0, 0, 1, 1]), 2, c, np.ones(4)) < 1.1e-8
        assert mine.guess.tolist() == [0, 0, 1, 1]


def test_logistic_does_not_depend_on_the_threads():
    rng = np.random.default_rng(6)
    for classes in (2, 5):
        # From 1000 rows on, more than one thread is used.
        rows, labels = bag(rng, 1100, 50, classes)
        one, many = (logistic(rows, labels, rows[:20], classes, threads=threads) for threads in (1, 4))
        for left, right in ((one.weights, many.weights), (one.intercepts, many.intercepts), (one.chances, many.chances)):
            assert left.tobytes() == right.tobytes()


def test_logistic_without_a_fit():
    rows, labels = bag(np.random.default_rng(7), 50, 6, 3)
    assert logistic(rows, labels, rows, 3, rounds=0) is None
    assert logistic(rows, labels, rows, 3, rounds=1) is None
    assert logistic(rows, labels, rows, 3, tolerance=0.0, rounds=20) is None
    odd = rows.copy()
    odd.data[3] = np.nan
    assert logistic(odd, labels, rows, 3) is None
    # Zeros, or a class that no row has, don't stop it. A spot past the width doesn't count.
    empty = logistic(csr_matrix((4, 3)), [0, 1, 1, 1], csr_matrix((1, 3)), 2)
    close(empty.chances, [[0.25, 0.75]], atol=1e-7)
    assert (empty.weights == 0).all()
    wide = [[(0, 1.0), (9, 5.0)], [(1, 3.0)]]
    line = f"spot_logistic 1 2 100 {to_word(1.0)} {to_word(1e-8)} 2 {{}} {counts([0, 1])} {vector([])} {spots([])}"
    assert run([line.format(spots(wide))]) == run([line.format(spots([wide[0][:1], wide[1]]))])
