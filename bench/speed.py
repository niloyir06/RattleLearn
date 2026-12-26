"""Times the library against scikit-learn, on the same data and the same machine.

    python3 bench/speed.py PROGRAM [--threads COUNT] [--width COLUMNS] [--json FILE] [--only OPERATION] [--most ROWS]

PROGRAM is the built `bench`. For each operation and size this prints the median time of the library, of scikit-learn
on one thread, and then of the library on some threads and of scikit-learn as it comes, which is on as many threads as it
likes (forests get `n_jobs=-1`). In the library only what is in `THREADED` can use more than one, so all else has one time. Both are timed inside their own process with the data already in memory, so neither reading the data nor starting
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
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent.parent / "parity"))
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


def neighbors(d, program):
    def theirs():
        spent, guess = timed(lambda: KNeighborsClassifier(5).fit(d.x, d.classes).predict(d.points))
        return [spent], guess

    def mine(guess, threads):
        times, words = ours(program, "neighbors", threads, CLASSES, 5, matrix(d.x), counts(d.classes), matrix(d.points))
        return times, agreement(ints(words), guess, 1)
    return [f"KNeighborsClassifier, {len(d.points)} points"], theirs, mine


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
        times, words = ours(program, "tree", WIDTH, CLASSES, 5, matrix(d.x), counts(d.classes))
        return times, agreement(ints(words), guess, 0.9)
    return ["DecisionTreeClassifier fit", "DecisionTreeClassifier predict"], theirs, mine


def about_as_good(mine, theirs, slack=0.02):
    """What is random differs, or the bins, so only the scores on the training rows are compared. With 10,000 rows of 100
    columns, boosting's accuracy on one data set was up to 0.01 above or below, and on average over 16 the same."""
    assert mine > theirs - slack, (mine, theirs)
    return f"score {mine:.3f} and {theirs:.3f}"


def forest_classes(d, program):
    tries = max(1, int(WIDTH**0.5))

    def theirs(jobs):
        fit, model = timed(lambda: RandomForestClassifier(20, random_state=0, n_jobs=jobs).fit(d.x, d.classes))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "forest-classes", threads, 20, tries, WIDTH, CLASSES, matrix(d.x), counts(d.classes))
        return times, about_as_good(np.mean(ints(words) == d.classes), np.mean(guess == d.classes))
    return ["RandomForestClassifier fit", "RandomForestClassifier predict"], theirs, mine


def forest_numbers(d, program):
    def theirs(jobs):
        fit, model = timed(lambda: RandomForestRegressor(10, random_state=0, n_jobs=jobs).fit(d.x, d.y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        times, words = ours(program, "forest-numbers", threads, 10, WIDTH, matrix(d.x), vector(d.y))
        return times, about_as_good(r2_score(d.y, floats(words)), r2_score(d.y, guess))
    return ["RandomForestRegressor fit", "RandomForestRegressor predict"], theirs, mine


def boosting(d, program, kind):
    options = dict(max_iter=20, max_depth=6, max_leaf_nodes=None, early_stopping=False)
    y = {"numbers": d.y, "chances": d.two, "classes": d.classes}[kind]

    def theirs():
        make = HistGradientBoostingRegressor if kind == "numbers" else HistGradientBoostingClassifier
        fit, model = timed(lambda: make(min_samples_leaf=20 if kind == "numbers" else 1, **options).fit(d.x, y))
        use, guess = timed(lambda: model.predict(d.x))
        return [fit, use], guess

    def mine(guess, threads):
        shown = vector(y) if kind == "numbers" else counts(y)
        times, words = ours(program, "boosting", kind, threads, 20, 6, WIDTH, CLASSES, matrix(d.x), shown)
        if kind == "numbers":
            return times, about_as_good(r2_score(y, floats(words)), r2_score(y, guess))
        answers = floats(words) > 0.5 if kind == "chances" else ints(words)
        return times, about_as_good(np.mean(answers == y), np.mean(guess == y))
    name = {"numbers": "HistGradientBoostingRegressor", "chances": "HistGradientBoosting, 2 classes",
            "classes": f"HistGradientBoosting, {CLASSES} classes"}[kind]
    return [f"{name} fit", f"{name} predict"], theirs, mine


def boosted_numbers(d, program):
    return boosting(d, program, "numbers")


def boosted_two(d, program):
    return boosting(d, program, "chances")


def boosted_many(d, program):
    return boosting(d, program, "classes")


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
        times, words = ours(program, "principal", threads, WIDTH, 5, matrix(d.blobs))
        return times, close(np.abs(floats(words)), np.abs(result), 1e-6)
    return ["PCA (5) fit", "PCA transform"], theirs, mine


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


def spread(d, program):
    def theirs():
        spent, _ = timed(lambda: kmeans_plusplus(d.blobs, 8, n_local_trials=4, random_state=0))
        return [spent], None

    def mine(result, threads):
        times, words = ours(program, "spread", threads, 8, matrix(d.blobs))
        return times, "random"
    return ["k-means++ starts (8)"], theirs, mine


# The most rows to try. A tree's time grows with the square of them.
OPERATIONS = {
    scaler: 100_000, classification: 100_000, regression: 100_000, squares: 100_000, ridge: 100_000,
    logistic: 100_000, neighbors: 100_000, kmeans: 100_000, bayes: 100_000, tree: 100_000,
    forest_classes: 100_000, forest_numbers: 100_000, boosted_numbers: 100_000, boosted_two: 100_000, boosted_many: 100_000,
    prepare: 100_000, principal: 100_000, lasso: 100_000, one_vs_rest: 100_000, multinomial: 100_000, area: 100_000, spread: 100_000,
}
THREADED = {
    squares, ridge, neighbors, kmeans, forest_classes, forest_numbers, boosted_numbers, boosted_two, boosted_many,
    principal, lasso, one_vs_rest, multinomial, spread,
}
JOBS = {forest_classes, forest_numbers}  # These take scikit-learn's `n_jobs`.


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
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--json")
    parser.add_argument("--only")
    parser.add_argument("--most", type=int, default=100_000)
    options = parser.parse_args()
    WIDTH = options.width
    warnings.filterwarnings("ignore")
    found = []
    print(f"| Operation | Rows | Library, 1 thread | sklearn, 1 thread | Ratio | Library, {options.threads} threads | sklearn | Ratio | Results |")
    print("|---|---|---|---|---|---|---|---|---|")
    for operation, most in OPERATIONS.items():
        if options.only and operation.__name__ != options.only:
            continue
        for n in (100, 1000, 10_000, 100_000):
            # With no more rows than columns, least squares has many best answers, so there is nothing to compare.
            if n > min(most, options.most) or (operation is squares and n <= WIDTH + 1):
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
            shared = mine(result, options.threads)[0] if operation in THREADED else times
            for name, a, b, c, d in zip(names, times, single, shared, usual, strict=True):
                found.append(dict(name=name, rows=n, library=a, single=b, shared=c, usual=d, results=verdict))
                print(f"| {name} | {n} | {pretty(a)} | {pretty(b)} | {a / b:.2g} | {pretty(c)} | {pretty(d)} | {c / d:.2g} | {verdict} |", flush=True)
    if options.json:
        Path(options.json).write_text(json.dumps(found, indent=1))


main()
