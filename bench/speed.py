"""Times the library against scikit-learn, on the same data and the same machine.

    python3 bench/speed.py PROGRAM [--threads COUNT] [--width COLUMNS] [--json FILE] [--only OPERATION] [--start OPERATION] [--most ROWS]

PROGRAM is the built `bench`. For each operation and size this prints the median time of the library, of scikit-learn
on one thread, and then of the library on some threads and of scikit-learn as it comes, which is on as many threads as it
likes (forests and `DBSCAN` get `n_jobs=-1`). In the library only what is in `THREADED` can use more than one, so all else has one time. Both are timed inside their own process with the data already in memory, so neither reading the data nor starting
a program counts. Each row also checks that the two computed the same thing.
"""

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, kmeans_plusplus
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingGridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import (
    BaggingClassifier, StackingClassifier, VotingClassifier,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score, cohen_kappa_score, f1_score, matthews_corrcoef, mean_absolute_percentage_error, mean_pinball_loss, median_absolute_error,
    precision_recall_curve, roc_curve, top_k_accuracy_score,
    accuracy_score, adjusted_mutual_info_score, adjusted_rand_score, calinski_harabasz_score, confusion_matrix, davies_bouldin_score, mean_squared_error,
    normalized_mutual_info_score, r2_score, roc_auc_score, silhouette_samples,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent.parent / "parity"))
import everyday  # noqa: E402
import features  # noqa: E402
from harness import counts, matrix, of_word, to_word, vector  # noqa: E402

WIDTH = 20
CLASSES = 3
PAUSE = 0.3  # seconds. NumPy's idle threads keep spinning for about 0.1 after a product, which would slow what is next.


def timed(work):
    """The median time in seconds, by the same rule as in `main.rt`, and the last result."""
    spent = []
    while not (len(spent) >= 5 and sum(spent) >= 0.2 or sum(spent) >= 3):
        start = time.perf_counter()
        result = work()
        spent.append(time.perf_counter() - start)
    return sorted(spent)[len(spent) // 2], result


def ours(program, *request):
    done = subprocess.run([program], input=" ".join(map(str, request)) + "\n", capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    first, second = done.stdout.splitlines()
    return [int(word) / 1e9 for word in first.split()[1:]], second.split()


def floats(words):
    return np.array([of_word(word) for word in words])


def ints(words):
    return np.array([int(word) for word in words])


def close(mine, theirs, rtol=1e-7):
    np.testing.assert_allclose(mine, theirs, rtol=rtol, atol=1e-7)
    return "same"


def agreement(mine, theirs, least):
    share = float(np.mean(mine == theirs))
    assert share >= least, share
    return "same" if share == 1 else f"{share:.2%} same"


class Data:
    def __init__(self, n):
        rng = np.random.default_rng(n)
        self.n = n
        self.x = rng.normal(size=(n, WIDTH))
        score = self.x @ rng.normal(size=WIDTH) + rng.normal(size=n)
        self.y = 3 * score + rng.normal(size=n)
        self.classes = np.digitize(score, np.quantile(score, [1 / 3, 2 / 3]))
        self.two = (score > 0).astype(int)
        self.guess = np.where(rng.random(n) < 0.8, self.classes, rng.integers(0, CLASSES, n))
        self.points = rng.normal(size=(min(n, 1000), WIDTH))
        middles = rng.normal(size=(8, WIDTH)) * 2
        self.blobs = middles[rng.integers(0, 8, n)] + rng.normal(size=(n, WIDTH)) * 2
        self.start = self.blobs[:8].copy()


# Each operation gives its parts' names, a function that times scikit-learn, and one that times the library and compares.

def scaler(d, program):
    def theirs():
        fit, model = timed(lambda: StandardScaler().fit(d.x))
        use, there = timed(lambda: model.transform(d.x))
        return [fit, use], (model, there)

    def mine(result, threads):
        times, words = ours(program, "scaler", WIDTH, matrix(d.x))
        model, there = result
        return times, close(floats(words), np.concatenate([model.mean_, there[-1]]))
    return ["StandardScaler fit", "StandardScaler transform"], theirs, mine


def classification(d, program):
    def theirs():
        first, accuracy = timed(lambda: accuracy_score(d.classes, d.guess))
        second, table = timed(lambda: confusion_matrix(d.classes, d.guess))
        return [first, second], (accuracy, table)

    def mine(result, threads):
        times, words = ours(program, "classification", CLASSES, counts(d.classes), counts(d.guess))
        assert (ints(words[1:]) == result[1].ravel()).all()
        return times, close(floats(words[:1]), result[0])
    return ["accuracy_score", "confusion_matrix"], theirs, mine


def regression(d, program):
    guess = d.y + d.x[:, 0]

    def theirs():
        first, error = timed(lambda: mean_squared_error(d.y, guess))
        second, r2 = timed(lambda: r2_score(d.y, guess))
        return [first, second], [error, r2]

    def mine(result, threads):
        times, words = ours(program, "regression", vector(d.y), vector(guess))
        return times, close(floats(words), result)
    return ["mean_squared_error", "r2_score"], theirs, mine


def line(d, program, make, alpha, name):
    def theirs():
        fit, model = timed(lambda: make().fit(d.x, d.y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], [*model.coef_, model.intercept_, guess[-1]]

    def mine(result, threads):
        times, words = ours(program, "ridge", threads, WIDTH, to_word(alpha), to_word(1e-8), matrix(d.x), vector(d.y))
        return times, close(floats(words), result)
    return [f"{name} fit", f"{name} predict"], theirs, mine


def squares(d, program):
    return line(d, program, LinearRegression, 0, "LinearRegression")


def ridge(d, program):
    return line(d, program, lambda: Ridge(alpha=1.0), 1, "Ridge")


def logistic(d, program):
    def theirs():
        fit, model = timed(lambda: LogisticRegression().fit(d.x, d.two))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], (model, guess)

    def mine(result, threads):
        # scikit-learn's default tolerance of 1e-4 is for the mean loss, and the library's is for the summed one.
        times, words = ours(program, "logistic", WIDTH, to_word(1), to_word(1e-4 * d.n), matrix(d.x), counts(d.two))
        model, guess = result
        np.testing.assert_allclose(floats(words[:WIDTH]), model.coef_[0], rtol=0.02, atol=0.02)
        return times, agreement(ints(words[WIDTH + 1:]), guess, 0.98)
    return ["LogisticRegression fit", "LogisticRegression predict"], theirs, mine


def neighbors(d, program, x=None, points=None, weights="uniform"):
    x, points = (d.x, d.points) if x is None else (x, points)

    def theirs():
        spent, guess = timed(lambda: KNeighborsClassifier(5, weights=weights).fit(x, d.classes).predict(points))
        return [spent], guess

    def mine(guess, threads):
        times, words = ours(program, "neighbors" if weights == "uniform" else "neighbors-close", threads, CLASSES, 5, matrix(x), counts(d.classes), matrix(points))
        return times, agreement(ints(words), guess, 1)
    return [f"KNeighborsClassifier{'' if weights == 'uniform' else ' by distance'}, {x.shape[1]} columns, {len(points)} points"], theirs, mine


def neighbors_few(d, program):
    rng = np.random.default_rng(d.n)
    return neighbors(d, program, rng.normal(size=(d.n, 3)), rng.normal(size=(min(d.n, 1000), 3)))


def neighbors_many(d, program):
    rng = np.random.default_rng(d.n)
    return neighbors(d, program, rng.normal(size=(d.n, 3)), rng.normal(size=(min(d.n, 10_000), 3)))


def neighbors_close(d, program):
    rng = np.random.default_rng(d.n)
    return neighbors(d, program, rng.normal(size=(d.n, 3)), rng.normal(size=(min(d.n, 10_000), 3)), "distance")


def density(d, program, width=3):
    rng = np.random.default_rng(d.n)
    centers = rng.uniform(-10, 10, size=(12, width))
    rows = centers[rng.integers(0, 12, d.n)] + rng.normal(size=(d.n, width))
    # About as many near rows whatever the size is.
    reach = 0.6 * (1000 / d.n) ** (1 / width)

    def theirs(jobs):
        spent, model = timed(lambda: DBSCAN(eps=reach, min_samples=5, n_jobs=jobs).fit(rows))
        return [spent], model.labels_

    def mine(result, threads):
        times, words = ours(program, "density", threads, to_word(reach), 5, matrix(rows))
        return times, agreement(ints(words) - 1, result, 1)
    return [f"DBSCAN, {width} columns"], theirs, mine


def density_wide(d, program):
    return density(d, program, 10)


def in_order(labels):
    """The same clusters, numbered in the order of their first rows."""
    _, first, back = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[back]


def joining(d, program, linkage="ward", rows=None):
    ties, rows = rows is not None, d.x[:, :8] if rows is None else rows
    name = ["ward", "average", "complete", "single"].index(linkage)

    def theirs():
        spent, model = timed(lambda: AgglomerativeClustering(8, linkage=linkage).fit(rows))
        return [spent], in_order(model.labels_)

    def mine(result, threads):
        times, words = ours(program, "hierarchy", threads, name, 8, matrix(rows))
        # With ties there is more than one right answer.
        return times, "not compared" if ties else agreement(ints(words), result, 1)
    return [f"AgglomerativeClustering, {linkage}{', ties' if ties else ''}"], theirs, mine


def joining_average(d, program):
    return joining(d, program, "average")


def joining_complete(d, program):
    return joining(d, program, "complete")


def joining_single(d, program):
    return joining(d, program, "single")


def joining_grid(d, program):
    """Points on a grid, so that most joins are one of many that are equally good."""
    return joining(d, program, "single", np.round(d.x[:, :2] * 25))


def joining_coarse(d, program):
    return joining(d, program, "single", np.round(d.x[:, :8]))


def kmeans(d, program):
    def theirs():
        make = lambda: KMeans(8, init=d.start, n_init=1, max_iter=30, tol=0, algorithm="lloyd")
        spent, model = timed(lambda: make().fit(d.blobs))
        return [spent], model

    def mine(model, threads):
        times, words = ours(program, "kmeans", threads, WIDTH, model.n_iter_, matrix(d.start), matrix(d.blobs))
        close(floats(words[:1]), model.inertia_)
        return times, agreement(ints(words[1 + 8 * WIDTH:]), model.labels_, 1) + f", {model.n_iter_} rounds"
    return ["KMeans fit"], theirs, mine


def several(d, program, weights):
    """Ten starts of 8 clusters, with 4 tries for each center as scikit-learn has them, from the same random numbers."""
    def theirs():
        make = lambda: KMeans(8, n_init=10, algorithm="lloyd", random_state=0)
        spent, model = timed(lambda: make().fit(d.blobs, sample_weight=weights))
        return [spent], model

    def mine(model, threads):
        times, words = ours(program, "many_kmeans", threads, WIDTH, 8, 300, to_word(1e-4), 4, 10, vector([] if weights is None else weights), matrix(d.blobs))
        close(floats(words[:1]), model.inertia_, 1e-6)
        return times, "same inertia"
    return ["KMeans, 10 starts" + ("" if weights is None else ", weights")], theirs, mine


def kmeans_starts(d, program):
    return several(d, program, None)


def kmeans_weighted(d, program):
    return several(d, program, 0.5 + np.arange(len(d.blobs)) % 7)


def bayes(d, program):
    def theirs():
        fit, model = timed(lambda: GaussianNB().fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "bayes", WIDTH, CLASSES, to_word(1e-9), matrix(d.x), counts(d.classes))
        return times, agreement(ints(words), guess, 1)
    return ["GaussianNB fit", "GaussianNB predict"], theirs, mine


def tree(d, program):
    def theirs():
        fit, model = timed(lambda: DecisionTreeClassifier(max_depth=5, random_state=0).fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "tree", WIDTH, CLASSES, 5, WIDTH, matrix(d.x), counts(d.classes))
        return times, agreement(ints(words), guess, 0.9)
    return ["DecisionTreeClassifier fit", "DecisionTreeClassifier predict"], theirs, mine


def tree_numbers(d, program):
    def theirs():
        fit, model = timed(lambda: DecisionTreeRegressor(max_depth=5, random_state=0).fit(d.x, d.y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "tree-numbers", WIDTH, 5, WIDTH, matrix(d.x), vector(d.y))
        return times, np.mean(np.abs(floats(words) - guess) <= 1e-9 * np.abs(guess).max()) > 0.9
    return ["DecisionTreeRegressor fit", "DecisionTreeRegressor predict"], theirs, mine


def tree_some(d, program):
    def theirs():
        fit, model = timed(lambda: DecisionTreeClassifier(max_features=4, random_state=0).fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "tree", WIDTH, CLASSES, 999, 4, matrix(d.x), counts(d.classes))
        return times, agreement(ints(words), guess, 1)
    return ["DecisionTreeClassifier, 4 features per cut, fit", "DecisionTreeClassifier, 4 features per cut, predict"], theirs, mine


def tree_steps(d, program):
    def theirs():
        find, path = timed(lambda: DecisionTreeRegressor(max_depth=12, random_state=0).cost_complexity_pruning_path(d.x, d.y))
        return [find], path.ccp_alphas

    def mine(alphas, threads):
        times, words = ours(program, "tree-steps", WIDTH, 12, matrix(d.x), vector(d.y))
        return times, abs(floats(words).max() / alphas.max() - 1) < 1e-6
    return ["cost_complexity_pruning_path, depth 12"], theirs, mine


def about_as_good(rows, mine, theirs, slack=0.02):
    """What is random differs, or the bins, so only the scores on the training rows are compared. With 10,000 rows of 100
    columns, boosting's accuracy on one data set was up to 0.01 above or below, and on average over 16 the same. With 100 rows,
    one forest got up to 0.03 less or more, and on average over 1,400 with different seeds the same."""
    assert mine > theirs - (max(slack, 0.04) if rows < 1000 else slack), (mine, theirs)
    return f"score {mine:.3f} and {theirs:.3f}"


def forest_classes(d, program):
    tries = max(1, int(WIDTH**0.5))

    def theirs(jobs):
        fit, model = timed(lambda: RandomForestClassifier(20, random_state=0, n_jobs=jobs).fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "forest-classes", threads, 20, tries, WIDTH, CLASSES, matrix(d.x), counts(d.classes))
        return times, about_as_good(d.n, np.mean(ints(words) == d.classes), np.mean(guess == d.classes))
    return ["RandomForestClassifier fit", "RandomForestClassifier predict"], theirs, mine


def forest_numbers(d, program):
    def theirs(jobs):
        fit, model = timed(lambda: RandomForestRegressor(10, random_state=0, n_jobs=jobs).fit(d.x, d.y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "forest-numbers", threads, 10, WIDTH, matrix(d.x), vector(d.y))
        return times, about_as_good(d.n, r2_score(d.y, floats(words)), r2_score(d.y, guess))
    return ["RandomForestRegressor fit", "RandomForestRegressor predict"], theirs, mine


def extra_classes(d, program):
    tries = max(1, int(WIDTH**0.5))

    def theirs(jobs):
        fit, model = timed(lambda: ExtraTreesClassifier(20, random_state=0, n_jobs=jobs).fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "extra-classes", threads, 20, tries, WIDTH, CLASSES, matrix(d.x), counts(d.classes))
        return times, about_as_good(d.n, np.mean(ints(words) == d.classes), np.mean(guess == d.classes))
    return ["ExtraTreesClassifier fit", "ExtraTreesClassifier predict"], theirs, mine


def extra_numbers(d, program):
    def theirs(jobs):
        fit, model = timed(lambda: ExtraTreesRegressor(10, random_state=0, n_jobs=jobs).fit(d.x, d.y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "extra-numbers", threads, 10, WIDTH, matrix(d.x), vector(d.y))
        return times, about_as_good(d.n, r2_score(d.y, floats(words)), r2_score(d.y, guess))
    return ["ExtraTreesRegressor fit", "ExtraTreesRegressor predict"], theirs, mine


def boosting(d, program, kind):
    options = dict(max_iter=20, max_depth=6, max_leaf_nodes=None, early_stopping=False)
    y = {"numbers": d.y, "chances": d.two, "classes": d.classes}[kind]

    def theirs():
        make = HistGradientBoostingRegressor if kind == "numbers" else HistGradientBoostingClassifier
        fit, model = timed(lambda: make(min_samples_leaf=20, **options).fit(d.x, y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        shown = vector(y) if kind == "numbers" else counts(y)
        times, words = ours(program, "boosting", kind, threads, 20, 6, WIDTH, CLASSES, matrix(d.x), shown)
        if kind == "numbers":
            return times, about_as_good(d.n, r2_score(y, floats(words)), r2_score(y, guess))
        answers = floats(words) > 0.5 if kind == "chances" else ints(words)
        return times, about_as_good(d.n, np.mean(answers == y), np.mean(guess == y))
    name = {"numbers": "HistGradientBoostingRegressor", "chances": "HistGradientBoosting, 2 classes",
            "classes": f"HistGradientBoosting, {CLASSES} classes"}[kind]
    return [f"{name} fit", f"{name} predict"], theirs, mine


def boosted_numbers(d, program):
    return boosting(d, program, "numbers")


def boosted_two(d, program):
    return boosting(d, program, "chances")


def boosted_many(d, program):
    return boosting(d, program, "classes")


def boosted_judged(d, program):
    def theirs():
        fit, model = timed(lambda: HistGradientBoostingClassifier(
            max_iter=20, max_depth=6, max_leaf_nodes=None, min_samples_leaf=20, early_stopping=True, scoring="accuracy", n_iter_no_change=21,
            random_state=0).fit(d.x, d.two))
        return [fit], model.predict(d.x)

    def mine(guess, threads):
        times, words = ours(program, "judged", threads, 20, 6, WIDTH, matrix(d.x), counts(d.two))
        return times, about_as_good(d.n, np.mean(ints(words) == d.two), np.mean(guess == d.two))
    return ["HistGradientBoosting, judged by accuracy"], theirs, mine


def prepare(d, program):
    rng = np.random.default_rng(d.n)
    holes, codes = d.x.copy(), rng.integers(0, 10, (d.n, 4)).astype(float)
    holes[rng.random(holes.shape) < 0.1] = np.nan

    def theirs():
        fill, filled = timed(lambda: SimpleImputer(strategy="median").fit(holes))
        use, full = timed(lambda: filled.transform(holes))
        scale, robust = timed(lambda: RobustScaler().fit(d.x))
        mark, marked = timed(lambda: OneHotEncoder(sparse_output=False).fit(codes))
        show, marks = timed(lambda: marked.transform(codes))
        multiply, squares = timed(lambda: PolynomialFeatures(2, include_bias=False).fit_transform(d.x))
        return [fill, use, scale, mark, show, multiply], np.concatenate([full[-1], robust.transform(d.x[-1:])[0], marks[-1], squares[-1]])

    def mine(result, threads):
        times, words = ours(program, "prepare", WIDTH, matrix(d.x), matrix(holes), matrix(codes))
        return times, close(floats(words), result)
    return ["SimpleImputer (median) fit", "SimpleImputer transform", "RobustScaler fit", "OneHotEncoder fit", "OneHotEncoder transform",
            "PolynomialFeatures (2)"], theirs, mine


def principal(d, program):
    def theirs():
        fit, model = timed(lambda: PCA(5).fit(d.blobs))
        use, there = timed(lambda: model.transform(d.blobs))
        return [fit, use], there[-1]

    def mine(result, threads):
        times, words = ours(program, "principal", 0, threads, WIDTH, 5, matrix(d.blobs))
        return times, close(np.abs(floats(words)), np.abs(result), 1e-6)
    return ["PCA (5) fit", "PCA transform"], theirs, mine


def exact_principal(d, program):
    def theirs():
        fit, model = timed(lambda: PCA(5, svd_solver="full").fit(d.blobs))
        return [fit], model.transform(d.blobs[-1:])[0]

    def mine(result, threads):
        times, words = ours(program, "principal", 1, threads, WIDTH, 5, matrix(d.blobs))
        return times[:1], close(np.abs(floats(words)), np.abs(result), 1e-6)
    return ["PCA (5, full) fit"], theirs, mine


def texts(d, program):
    # 200 words each, about as common as in a language.
    rng = np.random.default_rng(d.n)
    names = np.array([f"{int(i) * 7919 % 1000003:x}w"[:: 1 if i % 2 else -1] for i in range(1, 50_001)])
    shares = 1 / np.arange(1, 50_001)
    items = [" ".join(row) for row in names[rng.choice(50_000, size=(d.n, 200), p=shares / shares.sum())]]

    def theirs():
        first, model = timed(lambda: CountVectorizer().fit(items))
        second, table = timed(lambda: model.transform(items))
        third, weights = timed(lambda: TfidfTransformer().fit(table))
        fourth, there = timed(lambda: weights.transform(table))
        last = there[-1]
        last.sort_indices()
        return [first, second, third, fourth], (table.shape[1], last)

    def mine(result, threads):
        times, words = ours(program, "texts", threads, d.n, *("x" + item.encode().hex() for item in items))
        width, last = result
        assert int(words[0]) == width and [int(word) for word in words[1::2]] == last.indices.tolist()
        return times, close(floats(words[2::2]), last.data)
    return ["Word list fit", "Word counts", "TF-IDF fit", "TF-IDF transform"], theirs, mine


def mixed(d, program):
    """20 numbers and a text of 30 words in each row."""
    rng = np.random.default_rng(d.n)
    names = np.array([f"{int(i) * 7919 % 1000003:x}w" for i in range(1, 50_001)])
    shares = 1 / np.arange(1, 50_001)
    items = [" ".join(row) for row in names[rng.choice(50_000, size=(d.n, 30), p=shares / shares.sum())]]
    table = pandas.DataFrame(d.x).assign(text=items)
    table.columns = table.columns.astype(str)

    def theirs():
        start = ColumnTransformer([("numbers", StandardScaler(), list(table.columns[:-1])), ("text", TfidfVectorizer(), "text")], sparse_threshold=1.0)
        fit, model = timed(lambda: start.fit(table))
        use, there = timed(lambda: model.transform(table))
        return [fit, use], there[[-1]]

    def mine(result, threads):
        times, words = ours(program, "mixed", threads, d.x.shape[1], matrix(d.x), d.n, *("x" + item.encode().hex() for item in items))
        assert int(words[0]) == result.shape[1]
        row = np.zeros(result.shape[1])
        row[[int(word) for word in words[1::2]]] = floats(words[2::2])
        np.testing.assert_allclose(row, result.toarray()[0], atol=1e-9)
        return times, "same"
    return ["ColumnTransformer (numbers and a text) fit", "ColumnTransformer transform"], theirs, mine


def text_classes(d, program, classes=8):
    # The classes differ in how common some of the words are.
    rng = np.random.default_rng(d.n)
    names = np.array([f"{int(i) * 7919 % 1000003:x}w" for i in range(1, 50_001)])
    shares = 1 / np.arange(1, 50_001) * rng.gamma(1.0, size=(classes, 50_000))
    labels = rng.integers(0, classes, d.n)
    items = [" ".join(names[rng.choice(50_000, size=100, p=shares[label] / shares[label].sum())]) for label in labels]

    def theirs():
        table = TfidfVectorizer().fit_transform(items)
        first, model = timed(lambda: MultinomialNB().fit(table, labels))
        second, guess = timed(lambda: model.predict(table))
        third, model = timed(lambda: LogisticRegression().fit(table, labels))
        fourth, other = timed(lambda: model.predict(table))
        return [first, second, third, fourth], np.concatenate([guess, other])

    def mine(result, threads):
        times, words = ours(program, "text_classes", threads, classes, to_word(1e-4), d.n, *("x" + item.encode().hex() for item in items), counts(labels))
        return times, agreement(ints(words), result, 0.99)
    kind = f"({classes} classes of texts)"
    return [f"MultinomialNB {kind} fit", "MultinomialNB predict", f"LogisticRegression {kind} fit", "LogisticRegression predict"], theirs, mine


def text_pairs(d, program):
    return text_classes(d, program, 2)


def lasso(d, program):
    def theirs():
        fit, model = timed(lambda: Lasso(alpha=0.5).fit(d.x, d.y))
        return [fit], model.coef_

    def mine(result, threads):
        times, words = ours(program, "lasso", threads, WIDTH, to_word(0.5), matrix(d.x), vector(d.y))
        np.testing.assert_allclose(floats(words), result, atol=1e-2)
        return times, "same to 1e-2"
    return ["Lasso fit"], theirs, mine


def one_vs_rest(d, program):
    def theirs():
        fit, model = timed(lambda: OneVsRestClassifier(LogisticRegression()).fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "one_vs_rest", threads, WIDTH, CLASSES, to_word(1e-4 * d.n), matrix(d.x), counts(d.classes))
        return times, agreement(ints(words), guess, 0.98)
    return ["OneVsRest(LogisticRegression) fit", "OneVsRest predict"], theirs, mine


def margin_lines(d, program):
    def theirs():
        fit, model = timed(lambda: LinearSVC().fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "vector-lines", threads, WIDTH, CLASSES, to_word(1e-4), matrix(d.x), counts(d.classes))
        return times, agreement(ints(words), guess, 0.98)
    return ["LinearSVC (3 classes) fit", "LinearSVC (3 classes) predict"], theirs, mine


def margin_two(d, program):
    def theirs():
        fit, model = timed(lambda: LinearSVC().fit(d.x, d.two))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "vector-lines", threads, WIDTH, 2, to_word(1e-4), matrix(d.x), counts(d.two))
        return times, agreement(ints(words), guess, 0.98)
    return ["LinearSVC (2 classes) fit", "LinearSVC (2 classes) predict"], theirs, mine


def margin_tube(d, program):
    def theirs():
        settings = LinearSVR(epsilon=0.1, loss="squared_epsilon_insensitive", dual=False)
        fit, model = timed(lambda: settings.fit(d.x, d.y))
        return [fit], model.coef_

    def mine(result, threads):
        times, words = ours(program, "vector-tube", WIDTH, to_word(1e-4), matrix(d.x), vector(d.y))
        np.testing.assert_allclose(floats(words), result, rtol=0.05, atol=0.05)
        return times, "same to 5e-2"
    return ["LinearSVR fit"], theirs, mine


ACTIVATIONS = ["identity", "logistic", "tanh", "relu"]
KERNELS = {  # What scikit-learn calls each kernel, and our words for it.
    "linear": (dict(kernel="linear"), (0,)),
    "rbf": (dict(kernel="rbf", gamma=1 / 20), (1, to_word(1 / 20))),
    "polynomial": (dict(kernel="poly", gamma=1 / 20, coef0=1.0, degree=3), (2, to_word(1 / 20), to_word(1.0), 3)),
}


def machine_classes(name, many, c=1):
    def operation(d, program):
        settings, kernel = KERNELS[name]
        labels, classes = (d.classes, CLASSES) if many else (d.two, 2)

        def theirs():
            fit, model = timed(lambda: SVC(C=c, **settings).fit(d.x, labels))
            use, guess = timed(lambda: model.predict(d.x))
            return [fit, use], guess

        def mine(guess, threads):
            times, words = ours(program, "vector-classes", threads, WIDTH, classes, *kernel, to_word(1e-3), to_word(float(c)), matrix(d.x), counts(labels))
            return times, agreement(ints(words), guess, 0.99)
        title = f"SVC ({name}, {classes} classes{'' if c == 1 else f', C={c}'})"
        return [title + " fit", title + " predict"], theirs, mine
    operation.__name__ = f"machine_{name}_{'many' if many else 'two'}{'' if c == 1 else '_hard'}"
    return operation


MACHINES = [machine_classes("rbf", False), machine_classes("rbf", True), machine_classes("linear", False), machine_classes("polynomial", False)]
HARD = machine_classes("linear", False, 100)


def network_classes(name, kind, hidden=(100,), rounds=10):
    """10 rounds, since a whole run may stop a few rounds later or earlier than another one."""
    def operation(d, program):
        x, labels = load_digits(return_X_y=True) if kind == "digits" else (d.x, d.classes if kind == "many" else d.two)
        x = x / 16 if kind == "digits" else x
        classes = {"digits": 10, "many": CLASSES, "two": 2}[kind]

        def theirs():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit, model = timed(lambda: MLPClassifier(hidden_layer_sizes=hidden, activation=name, max_iter=rounds, random_state=0).fit(x, labels))
            use, guess = timed(lambda: model.predict(x))
            return [fit, use], (model, guess)

        def mine(result, threads):
            model, guess = result
            times, words = ours(program, "net-classes", threads, x.shape[1], classes, rounds, ACTIVATIONS.index(name), counts(hidden), matrix(x), counts(labels))
            assert abs(floats(words[:1])[0] / model.loss_ - 1) < 1e-6
            return times, agreement(ints(words[1:]), guess, 0.999)
        title = f"MLPClassifier ({name}, {'digits' if kind == 'digits' else f'{classes} classes'}, {hidden})"
        return [title + " fit", title + " predict"], theirs, mine
    operation.__name__ = f"network_{kind}_{name}" + ("" if len(hidden) == 1 else "_deep")
    return operation


NETWORKS = [network_classes("relu", "many"), network_classes("relu", "two"), network_classes("tanh", "many"), network_classes("logistic", "many"),
            network_classes("relu", "digits"), network_classes("relu", "digits", (100, 100))]


def network_whole(d, program):
    """L-BFGS for 50 rounds, or until a run is done. The runs part after some rounds, so only the losses are compared, and not closely."""
    def theirs():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit, model = timed(lambda: MLPClassifier(solver="lbfgs", max_iter=50, random_state=0).fit(d.x, d.classes))
        return [fit], model

    def mine(model, threads):
        times, words = ours(program, "net-whole", threads, WIDTH, CLASSES, 50, 3, counts([100]), matrix(d.x), counts(d.classes))
        return times[:1], floats(words[:1])[0] < model.loss_ * 1.25 + 1e-3
    return ["MLPClassifier (L-BFGS, relu, 3 classes) fit"], theirs, mine


def network_numbers(d, program):
    def theirs():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit, model = timed(lambda: MLPRegressor(max_iter=10, random_state=0).fit(d.x, d.y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "net-numbers", threads, WIDTH, 1, 10, 3, counts([100]), matrix(d.x), vector(d.y))
        return times, close(floats(words), guess, 1e-6)
    return ["MLPRegressor (relu) fit", "MLPRegressor (relu) predict"], theirs, mine


def machine_numbers(d, program):
    settings, kernel = KERNELS["rbf"]

    def theirs():
        fit, model = timed(lambda: SVR(**settings).fit(d.x, d.y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "vector-numbers", threads, WIDTH, *kernel, to_word(1e-3), matrix(d.x), vector(d.y))
        np.testing.assert_allclose(floats(words), guess, rtol=0.01, atol=0.01)
        return times, "same to 1e-2"
    return ["SVR (rbf) fit", "SVR (rbf) predict"], theirs, mine


def multinomial(d, program):
    def theirs():
        fit, model = timed(lambda: LogisticRegression().fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "multinomial", threads, WIDTH, CLASSES, to_word(1e-4 * d.n), matrix(d.x), counts(d.classes))
        return times, agreement(ints(words), guess, 0.99)
    return ["LogisticRegression (3 classes) fit", "LogisticRegression (3 classes) predict"], theirs, mine


def area(d, program):
    height = d.x[:, 0] + d.two

    def theirs():
        spent, found = timed(lambda: roc_auc_score(d.two, height))
        return [spent], found

    def mine(result, threads):
        times, words = ours(program, "scores", counts(d.two), vector(height))
        return times, close(floats(words)[0], result)
    return ["roc_auc_score"], theirs, mine


def groups(d, program, kinds=8):
    rng = np.random.default_rng(d.n)
    truth = rng.integers(0, min(kinds, d.n // 4), d.n)
    guess = np.where(rng.random(d.n) < 0.8, truth, rng.integers(0, min(kinds, d.n // 4), d.n))

    def theirs():
        rand, first = timed(lambda: adjusted_rand_score(truth, guess))
        told, second = timed(lambda: normalized_mutual_info_score(truth, guess))
        adjusted, third = timed(lambda: adjusted_mutual_info_score(truth, guess))
        return [rand, told, adjusted], [first, second, third]

    def mine(result, threads):
        times, words = ours(program, "agreement", counts(truth), counts(guess))
        return times, close(floats(words), result, 1e-10)
    return [f"adjusted_rand_score, {kinds} groups", f"normalized_mutual_info_score, {kinds} groups",
            f"adjusted_mutual_info_score, {kinds} groups"], theirs, mine


def many_groups(d, program):
    return groups(d, program, 1000)


def silhouettes(d, program):
    labels = np.arange(d.n) * 8 // d.n

    def theirs():
        spent, result = timed(lambda: silhouette_samples(d.blobs, labels))
        return [spent], result

    def mine(result, threads):
        times, words = ours(program, "silhouettes", threads, matrix(d.blobs), counts(labels))
        return times, close(floats(words), result)
    return ["silhouette_samples"], theirs, mine


def separation(d, program):
    labels = np.random.default_rng(d.n).integers(0, 8, d.n)

    def theirs():
        first, one = timed(lambda: calinski_harabasz_score(d.blobs, labels))
        second, two = timed(lambda: davies_bouldin_score(d.blobs, labels))
        return [first, second], [one, two]

    def mine(result, threads):
        times, words = ours(program, "separation", matrix(d.blobs), counts(labels))
        return times, close(floats(words), result, 1e-9)
    return ["calinski_harabasz_score", "davies_bouldin_score"], theirs, mine


def spread(d, program):
    def theirs():
        spent, (centers, _) = timed(lambda: kmeans_plusplus(d.blobs, 8, n_local_trials=4, random_state=0))
        return [spent], centers

    def mine(result, threads):
        times, words = ours(program, "spread", threads, 8, matrix(d.blobs))
        return times, close(floats(words), result.ravel(), 0)
    return ["k-means++ starts (8)"], theirs, mine


def measured(d, program):
    rng = np.random.default_rng(d.n)
    truth = rng.integers(0, CLASSES, d.n)
    guess = np.where(rng.random(d.n) < 0.7, truth, rng.integers(0, CLASSES, d.n))
    numbers = rng.normal(size=d.n)
    others = numbers + rng.normal(size=d.n)
    names = {
        "f1_score, weighted": lambda: f1_score(truth, guess, average="weighted"), "matthews_corrcoef": lambda: matthews_corrcoef(truth, guess),
        "cohen_kappa_score, quadratic": lambda: cohen_kappa_score(truth, guess, weights="quadratic"),
        "median_absolute_error": lambda: median_absolute_error(numbers, others),
        "mean_absolute_percentage_error": lambda: mean_absolute_percentage_error(numbers, others),
        "mean_pinball_loss": lambda: mean_pinball_loss(numbers, others, alpha=0.9),
    }

    def theirs():
        done = [timed(work) for work in names.values()]
        return [spent for spent, _ in done], [result for _, result in done]

    def mine(result, threads):
        times, words = ours(program, "measures", CLASSES, counts(truth), counts(guess), vector(numbers), vector(others))
        return times, close(floats(words), result)
    return list(names), theirs, mine


def curves(d, program):
    rng = np.random.default_rng(d.n)
    truth = np.append(rng.integers(0, 2, d.n - 2), [0, 1])
    scores = 1 / (1 + np.exp(-rng.normal(size=d.n) - truth))
    labels = np.append(np.arange(5), rng.integers(0, 5, d.n - 5))
    chances = rng.dirichlet(np.ones(5), d.n)
    names = {
        "roc_curve": lambda: roc_curve(truth, scores), "precision_recall_curve": lambda: precision_recall_curve(truth, scores),
        "calibration_curve": lambda: calibration_curve(truth, scores, n_bins=10), "average_precision_score": lambda: average_precision_score(truth, scores),
        "roc_auc_score, 5 classes": lambda: roc_auc_score(labels, chances, multi_class="ovr"),
        "top_k_accuracy_score": lambda: top_k_accuracy_score(labels, chances, k=2),
    }

    def theirs():
        done = [timed(work) for work in names.values()]
        roc, line, bins = (result for _, result in done[:3])
        return [spent for spent, _ in done], [roc[1][len(roc[1]) // 2], line[0][len(line[0]) // 2], bins[0][0], *(result for _, result in done[3:])]

    def mine(result, threads):
        times, words = ours(program, "curves", counts(truth), vector(scores), 5, counts(labels), matrix(chances))
        return times, close(floats(words), result)
    return list(names), theirs, mine


def teams(d, program):
    def two():
        return [("bayes", GaussianNB()), ("near", KNeighborsClassifier(5))]

    work = {
        "VotingClassifier, fit and chances": lambda: VotingClassifier(two(), voting="soft").fit(d.x, d.two).predict_proba(d.x),
        "BaggingClassifier, 10 trees, fit and chances":
            lambda: BaggingClassifier(DecisionTreeClassifier(max_depth=6), 10, random_state=0).fit(d.x, d.two).predict_proba(d.x),
        "StackingClassifier, 5 folds, fit and chances": lambda: StackingClassifier(two(), GaussianNB()).fit(d.x, d.two).predict_proba(d.x),
    }

    def theirs():
        done = [timed(one) for one in work.values()]
        return [spent for spent, _ in done], [done[0][1][0], done[2][1][0]]

    def mine(result, threads):
        times, words = ours(program, "teams", WIDTH, matrix(d.x), counts(d.two))
        found = floats(words)  # Bagging draws other samples.
        return times, close(np.concatenate([found[:2], found[4:]]), np.concatenate(result), 1e-5)
    return list(work), theirs, mine


def searches(d, program):
    strengths = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4]

    def halved():
        search = HalvingGridSearchCV(Ridge(), {"alpha": strengths}, scoring="neg_mean_squared_error", cv=5, factor=3, min_resources=d.n // 9, random_state=0)
        return search.fit(d.x, d.y)

    def theirs():
        first, scores = timed(lambda: cross_val_score(Ridge(), d.x, d.y, cv=TimeSeriesSplit(5), scoring="neg_mean_squared_error"))
        return [first, timed(halved)[0]], -scores[0]

    def mine(result, threads):
        times, words = ours(program, "searches", WIDTH, matrix(d.x), vector(d.y))
        return times, close(floats(words)[0], result, 1e-5)
    return ["cross_val_score, Ridge, TimeSeriesSplit(5)", "HalvingGridSearchCV, Ridge, 9 strengths"], theirs, mine


def corrected(d, program):
    def calibrated(method):
        return lambda: CalibratedClassifierCV(GaussianNB(), method=method, cv=5).fit(d.x, d.two).predict_proba(d.x)

    work = {
        "IsotonicRegression, fit and predict": lambda: IsotonicRegression(out_of_bounds="clip").fit(d.x[:, 0], d.y).predict(d.x[:, 0]),
        "CalibratedClassifierCV, sigmoid, 5 folds": calibrated("sigmoid"),
        "CalibratedClassifierCV, isotonic, 5 folds": calibrated("isotonic"),
    }

    def theirs():
        done = [timed(one) for one in work.values()]
        return [spent for spent, _ in done], np.concatenate([done[0][1][:2], done[1][1][0], done[2][1][0]])

    def mine(result, threads):
        times, words = ours(program, "corrected", WIDTH, matrix(d.x), counts(d.two), vector(d.y))
        return times, close(floats(words), result, 1e-3)
    return list(work), theirs, mine


# The most rows to try. A tree's time grows with the square of them.
OPERATIONS = {
    scaler: 100_000, classification: 100_000, regression: 100_000, squares: 100_000, ridge: 100_000,
    logistic: 100_000, neighbors: 100_000, neighbors_few: 100_000, neighbors_many: 100_000, neighbors_close: 100_000, kmeans: 100_000,
    kmeans_starts: 100_000, kmeans_weighted: 100_000, bayes: 100_000, tree: 100_000, tree_numbers: 100_000,
    tree_some: 100_000, tree_steps: 100_000,
    forest_classes: 100_000, forest_numbers: 100_000, extra_classes: 100_000, extra_numbers: 100_000, boosted_numbers: 100_000, boosted_two: 100_000, boosted_many: 100_000,
    boosted_judged: 100_000,
    prepare: 100_000, principal: 100_000, exact_principal: 100_000, lasso: 100_000, one_vs_rest: 100_000, multinomial: 100_000,
    margin_lines: 100_000, margin_two: 100_000, margin_tube: 100_000,
    **{operation: 10_000 for operation in MACHINES}, HARD: 1000, machine_numbers: 10_000, **{operation: 10_000 for operation in NETWORKS}, network_numbers: 10_000, network_whole: 10_000,
    area: 100_000, spread: 100_000,
    mixed: 10_000, texts: 10_000, text_classes: 10_000, text_pairs: 10_000,
    density: 100_000, density_wide: 100_000,
    groups: 100_000, many_groups: 100_000, silhouettes: 10_000, separation: 100_000,
    joining: 10_000, joining_average: 10_000, joining_complete: 10_000, joining_single: 10_000,
    joining_grid: 10_000, joining_coarse: 10_000,
    measured: 100_000, curves: 100_000, teams: 10_000, searches: 100_000, corrected: 100_000,
}
THREADED = {
    squares, ridge, neighbors, neighbors_few, neighbors_many, neighbors_close, kmeans, kmeans_starts, kmeans_weighted, forest_classes, forest_numbers, extra_classes, extra_numbers, boosted_numbers, boosted_two, boosted_many, boosted_judged,
    principal, exact_principal, lasso, one_vs_rest, multinomial, margin_lines, *MACHINES, HARD, machine_numbers, *NETWORKS, network_numbers, network_whole, spread, mixed, texts, text_classes, text_pairs,
    density, density_wide, joining, joining_average, joining_complete, joining_single, joining_grid, joining_coarse, silhouettes,
}
JOBS = {forest_classes, forest_numbers, extra_classes, extra_numbers, density, density_wide}  # These take scikit-learn's `n_jobs`.

# The least rows to try, for each column. With no more rows than columns, least squares has many best answers, so there is nothing to
# compare. With few more, Huber's best scale is 0, and a class has too few rows for a covariance of its own, so there are no answers.
LEAST = {"squares": 1, "steady": 3, "discriminant": 2 * CLASSES}

features.add(globals())
everyday.add(globals())


def pretty(seconds):
    for unit, size in (("s", 1), ("ms", 1e-3), ("µs", 1e-6)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return f"{seconds * 1e9:.3g} ns"


def main():
    global WIDTH
    parser = argparse.ArgumentParser()
    parser.add_argument("program")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--width", type=int, default=WIDTH, help="at least 5")
    parser.add_argument("--json")
    parser.add_argument("--only")
    parser.add_argument("--start")
    parser.add_argument("--most", type=int, default=100_000)
    options = parser.parse_args()
    WIDTH = options.width
    warnings.filterwarnings("ignore")
    found = []
    print(f"| Operation | Rows | Library, 1 thread | sklearn, 1 thread | Ratio | Library, {options.threads} threads | sklearn | Ratio | Results |")
    print("|---|---|---|---|---|---|---|---|---|")
    order = [operation.__name__ for operation in OPERATIONS]
    for operation, most in list(OPERATIONS.items())[order.index(options.start) if options.start else 0:]:
        if options.only and operation.__name__ != options.only:
            continue
        for n in (100, 1000, 10_000, 100_000):
            if n > min(most, options.most) or n < LEAST.get(operation.__name__, 0) * WIDTH + 2:
                continue
            names, theirs, mine = operation(Data(n), options.program)
            time.sleep(PAUSE)
            with threadpool_limits(1):
                before = time.process_time(), time.perf_counter()
                single, result = theirs(1) if operation in JOBS else theirs()
                busy = (time.process_time() - before[0]) / (time.perf_counter() - before[1])
                assert busy < 1.1, f"scikit-learn used {busy:.2f} threads"
            usual, _ = theirs(-1) if operation in JOBS else theirs()
            time.sleep(PAUSE)
            times, verdict = mine(result, 1)
            assert verdict, (operation.__name__, n)
            shared = mine(result, options.threads)[0] if operation in THREADED else times
            for name, a, b, c, d in zip(names, times, single, shared, usual, strict=True):
                found.append(dict(name=name, rows=n, library=a, single=b, shared=c, usual=d, results=verdict))
                print(f"| {name} | {n} | {pretty(a)} | {pretty(b)} | {a / b:.2g} | {pretty(c)} | {pretty(d)} | {c / d:.2g} | {verdict} |", flush=True)
    if options.json:
        Path(options.json).write_text(json.dumps(found, indent=1, default=str))


main()
