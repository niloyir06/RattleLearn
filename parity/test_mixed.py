"""Rows of numbers and two texts, against scikit-learn's `ColumnTransformer` and pipelines that begin with one."""

import numpy as np
import pandas
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from harness import SPECIAL, close, counts, matrix, run, same_bits, to_word, vector
from spots import Reader, documentation, texts, wordy
from test_text_pipelines import Study, WeightedStudy, folded, halves, splits
from test_words import reading


def mixed(rows):
    """Each row is its numbers and its two texts."""
    numbers, first, second = zip(*rows) if rows else ((), (), ())
    table = matrix(np.array(numbers, dtype=float)) if rows else "0"
    return f"{table} {texts(first)} {texts(second)}"


def frame(rows):
    numbers, first, second = zip(*rows)
    table = pandas.DataFrame(np.array(numbers, dtype=float), columns=[f"n{j}" for j in range(len(numbers[0]))])
    return table.assign(first=first, second=second)


def start(width, weigh=True, least_texts=1, **how):
    counting = lambda: CountVectorizer(min_df=least_texts, ngram_range=(how.get("shortest", 1), how.get("longest", 1)))
    first = make_pipeline(counting(), TfidfTransformer()) if weigh else counting()
    return ColumnTransformer(
        [("numbers", MinMaxScaler(), [f"n{j}" for j in range(width)]), ("first", first, "first"), ("second", counting(), "second")],
        sparse_threshold=1.0,
    )


def tickets(seed=0, width=3):
    """The first line and the rest of real texts, and numbers that say a little about the class."""
    items, labels = documentation(150)
    rng = np.random.default_rng(seed)
    numbers = rng.normal(size=(len(items), width)) * 10.0 ** rng.integers(-3, 4, size=width) * (1 + labels[:, None] / 3)
    lines = [text.partition("\n") for text in items]
    return [(row, first, rest[:400]) for row, (first, _, rest) in zip(numbers.tolist(), lines)], labels


# ---- What the rows are changed to


def pieces(rows, points, weigh=True, threads=2, **how):
    """The width, and for each point its numbers, its texts, what it becomes, and that with its zeros."""
    width = len(rows[0][0])
    reader = Reader(run([f"pieces {int(weigh)} {threads} {reading(**how)} {width} {mixed(rows)} {mixed(points)}"])[0])
    after, back = int(reader.next()), []
    for numbers, _, _ in points:
        back.append((reader.floats(len(numbers)), reader.texts(), reader.spots()[0]))
    full = reader.floats(len(points), after)
    assert not reader.rest()
    return after, back, full


@pytest.mark.parametrize("weigh", [False, True])
@pytest.mark.parametrize("longest", [1, 2])
def test_columns(weigh, longest):
    rows, labels = tickets()
    train, _, points, _ = halves(rows, labels)
    after, back, full = pieces(train, points, weigh, longest=longest)
    theirs = start(3, weigh, longest=longest).fit(frame(train)).transform(frame(points))
    assert theirs.shape == (len(points), after) and after > 1000
    close(full, theirs.toarray(), rtol=1e-12, atol=1e-15)
    for (numbers, first, second), (mine, own_texts, spots), row in zip(points, back, full):
        same_bits(mine, numbers)
        assert own_texts == [first.encode(), second.encode(), b""]
        assert [at for at, _ in spots] == np.flatnonzero(row).tolist()
        same_bits([value for _, value in spots], row[row != 0])


def test_ends():
    """Rows without numbers or texts, letters of more than one byte, bytes that are no text, and numbers that are none."""
    rng = np.random.default_rng(1)
    odd = ["", "ä ö", "日本 日本語", b"\xff\xfe ab ab", "x" * 300, "w1 w1 W1 w2", "\0 \n ab"]
    pick = lambda: odd[rng.integers(len(odd))]
    for width in (0, 1, 4):
        rows = [(rng.choice(SPECIAL, size=width).tolist(), pick(), pick()) for _ in range(20)]
        one, two = (pieces(rows, rows, threads=threads) for threads in (1, 3))
        for (numbers, first, second), (mine, own_texts, _) in zip(rows, one[1]):
            same_bits(mine, numbers)
            assert own_texts == [text if isinstance(text, bytes) else text.encode() for text in (first, second)] + [b""]
        same_bits(one[2].ravel(), two[2].ravel())
    after, back, full = pieces([([1.0], "", "")], [([2.0], "new words", "more")])
    # A column that is always the same is only moved, not scaled.
    assert after == 1 and full.tolist() == [[1.0]] and back[0][2] == [(0, 1.0)]
    after, _, full = pieces([([1.0], "aa", "aa bb"), ([3.0], "aa", "")], [([2.0], "aa", "bb bb zz")])
    assert after == 4 and full.tolist() == [[0.5, 1.0, 0.0, 2.0]]


# ---- Pipelines


def ask(name, rows, labels, points, folds, numbers, weigh=True, threads=2, least_texts=1, weights=None, **how):
    count, classes = int(folds.max()) + 1, int(labels.max()) + 1
    line = (
        f"mixed_study {name} {int(weigh)} {threads} {reading(**how)} {least_texts} {classes} {to_word(1e-9)} {vector(numbers)} "
        f"{len(rows[0][0])} {count} {counts(folds)} {mixed(rows)} {mixed(points)} {counts(labels)} {vector(weights if weights is not None else ())}"
    )
    make = Study if weights is None else WeightedStudy
    return make(run([line])[0], count, classes, len(points), len(numbers))


def model(name, value, **how):
    ends = {
        "bayes": lambda: MultinomialNB(alpha=value), "tree": lambda: DecisionTreeClassifier(max_depth=int(value), random_state=0),
        "logistic": lambda: LogisticRegression(C=value, tol=1e-9, max_iter=100_000),
    }
    return make_pipeline(start(3, **how), ends[name]())


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name, numbers", [("bayes", [1.0, 0.1, 0.01]), ("logistic", [1.0, 10.0, 0.1])])
@pytest.mark.parametrize("weigh", [False, True])
def test_pipelines(name, numbers, weigh, weighted):
    """The held out rows change neither the words nor the scale of the numbers. So the scores are scikit-learn's."""
    rows, labels, points, truth = halves(*tickets())
    weights = np.random.default_rng(2).integers(0, 4, size=len(rows)).astype(float) if weighted else None
    folds, table = folded(labels, 4), frame(rows)
    slack = 1 / min(np.bincount(folds)) + 1e-12 if name == "logistic" else 1e-12
    mine = ask(name, rows, labels, points, folds, numbers, weigh, weights=weights)
    first = model(name, numbers[0], weigh=weigh)
    step = first.steps[-1][0]
    params = {f"{step}__sample_weight": weights} if weighted else {}
    close(mine.scores, cross_val_score(first, table, labels, cv=splits(folds), params=params), rtol=0, atol=slack)
    losses = []
    for others, held in splits(folds):
        fitted = model(name, numbers[0], weigh=weigh).fit(table.iloc[others], labels[others], **{key: value[others] for key, value in params.items()})
        losses.append(log_loss(labels[held], fitted.predict_proba(table.iloc[held]), labels=np.arange(3)))
    close(mine.losses, losses, rtol=1e-5)
    found = GridSearchCV(first, {f"{step}__{'alpha' if name == 'bayes' else 'C'}": numbers}, cv=splits(folds)).fit(table, labels, **params)
    close(mine.means, found.cv_results_["mean_test_score"], rtol=0, atol=slack)
    if not weighted:
        theirs = first.fit(table, labels)
        close(mine.chances, theirs.predict_proba(frame(points)), rtol=0, atol=1e-4 if name == "logistic" else 1e-9)
        assert np.mean(theirs.predict(frame(points)) != mine.guess) <= (0.01 if name == "logistic" else 0)
        assert np.mean(mine.guess == truth) > 0.6


def test_trees_on_full_rows():
    """Of equally good cuts, scikit-learn takes a random one. So this only compares how good both are."""
    rows, labels, points, truth = halves(*tickets())
    folds = folded(labels, 4)
    mine = ask("tree", rows, labels, points, folds, [6.0, 2.0])
    theirs = cross_val_score(model("tree", 6.0), frame(rows), labels, cv=splits(folds))
    assert abs(np.mean(mine.scores) - np.mean(theirs)) < 0.05
    others = [np.mean(model("tree", 6.0).set_params(decisiontreeclassifier__random_state=seed).fit(frame(rows), labels).predict(frame(points)) == truth)
              for seed in range(5)]
    assert min(others) - 0.05 < np.mean(mine.guess == truth) < max(others) + 0.05


def test_all_columns_count():
    """A class that takes both texts and a number to tell."""
    rng = np.random.default_rng(3)
    first, second = wordy(rng, 600, most=20), wordy(rng, 600, most=20)
    numbers = rng.normal(size=600)
    signs = rng.integers(0, 2, size=(600, 2))
    rows = [([x, 0.0, 1.0], a + " yes" * int(p), b + " yes" * int(q)) for x, a, b, (p, q) in zip(numbers, first, second, signs)]
    labels = (numbers + 1.5 * signs[:, 0] - 1.5 * signs[:, 1] > 0).astype(int)
    folds = folded(labels, 4)
    whole = np.mean(ask("logistic", rows, labels, rows[:5], folds, [10.0], weigh=False).scores)
    theirs = cross_val_score(model("logistic", 10.0, weigh=False), frame(rows), labels, cv=splits(folds))
    assert whole > 0.8 and abs(whole - np.mean(theirs)) < 0.01
    for part in range(3):
        blank = [([0.0] * 3 if part == 0 else row[0], "" if part == 1 else row[1], "" if part == 2 else row[2]) for row in rows]
        assert np.mean(ask("logistic", blank, labels, rows[:5], folds, [10.0], weigh=False).scores) < whole - 0.05


def test_threads_change_nothing():
    rows, labels, points, _ = halves(*tickets())
    folds = folded(labels, 3)
    one, *others = [vars(ask("logistic", rows, labels, points, folds, [1.0], threads=threads)) for threads in (1, 2, 5)]
    for other in others:
        assert all(np.array_equal(one[key], other[key]) for key in one)
