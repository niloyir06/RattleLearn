"""Timings for discriminant analysis, baselines, and other everyday models."""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import classification_report
from sklearn.model_selection import KFold, learning_curve
from sklearn.naive_bayes import BernoulliNB, CategoricalNB
from sklearn.neighbors import NearestCentroid

from harness import counts, matrix, vector


def add(tools):
    """Adds the operations of this file to those of `speed.py`, whose names are in `tools`."""
    timed, ours, close, floats, classes = (tools[name] for name in ("timed", "ours", "close", "floats", "CLASSES"))

    def discriminant(d, program):
        def theirs():
            first, line = timed(lambda: LinearDiscriminantAnalysis().fit(d.x, d.classes))
            second, chances = timed(lambda: line.predict_proba(d.x))
            third, changed = timed(lambda: LinearDiscriminantAnalysis().fit(d.x, d.classes).transform(d.x))
            fourth, curve = timed(lambda: QuadraticDiscriminantAnalysis().fit(d.x, d.classes))
            fifth, others = timed(lambda: curve.predict_proba(d.x))
            return [first, second, third, fourth, fifth], np.concatenate([chances[0], np.abs(changed[0]), others[0]])

        def mine(result, threads):
            times, words = ours(program, "every-discriminant", threads, classes, d.x.shape[1], matrix(d.x), counts(d.classes))
            found = floats(words)
            found[classes:-classes] = np.abs(found[classes:-classes])
            return times, close(found, result, 1e-5)
        names = ["fit", "chances", "fit and transform"]
        return [f"LinearDiscriminantAnalysis {name}" for name in names] + ["QuadraticDiscriminantAnalysis fit", "QuadraticDiscriminantAnalysis chances"], theirs, mine

    def baseline(d, program):
        targets, weights = d.x[:, 0], np.abs(d.x[:, 1]) + 0.1

        def theirs():
            first, chances = timed(lambda: DummyClassifier(strategy="prior").fit(d.x, d.classes).predict_proba(d.x))
            second, middle = timed(lambda: DummyRegressor(strategy="median").fit(d.x, targets).predict(d.x))
            third, heavy = timed(lambda: DummyRegressor(strategy="median").fit(d.x, targets, weights).predict(d.x))
            return [first, second, third], np.concatenate([chances[0], middle[:1], heavy[:1]])

        def mine(result, threads):
            times, words = ours(program, "every-baseline", classes, d.x.shape[1], matrix(d.x), counts(d.classes), vector(targets), vector(weights))
            return times, close(floats(words), result, 1e-12)
        return ["DummyClassifier", "DummyRegressor by the median", "DummyRegressor by the median with weights"], theirs, mine

    def category_bayes(d, program):
        codes = np.floor(np.clip(np.abs(d.x) * 4, 0, 15))

        def theirs():
            first, yes_no = timed(lambda: BernoulliNB().fit(d.x, d.classes))
            second, chances = timed(lambda: yes_no.predict_proba(d.x))
            third, many = timed(lambda: CategoricalNB().fit(codes, d.classes))
            fourth, others = timed(lambda: many.predict_proba(codes))
            return [first, second, third, fourth], np.concatenate([chances[0], others[0]])

        def mine(result, threads):
            times, words = ours(program, "every-bayes", threads, classes, d.x.shape[1], matrix(d.x), matrix(codes), counts(d.classes))
            return times, close(floats(words), result, 1e-9)
        return ["BernoulliNB fit", "BernoulliNB chances", "CategoricalNB fit", "CategoricalNB chances"], theirs, mine

    def center(d, program):
        def theirs():
            first, model = timed(lambda: NearestCentroid(shrink_threshold=0.5).fit(d.x, d.classes))
            second, found = timed(lambda: model.predict(d.x))
            third, chances = timed(lambda: model.predict_proba(d.x))
            return [first, second, third], np.concatenate([found.astype(float), chances[0]])

        def mine(result, threads):
            times, words = ours(program, "every-center", threads, classes, d.x.shape[1], matrix(d.x), counts(d.classes))
            found = np.concatenate([np.array(words[:len(d.x)], float), floats(words[len(d.x):])])
            return times, close(found, result, 1e-9)
        return ["NearestCentroid fit", "NearestCentroid predict", "NearestCentroid chances"], theirs, mine

    def kernel_regression(d, program):
        points, targets = d.x[:1000] + 0.1, np.sin(d.x[:, 0]) + d.x[:, 1] ** 2

        def theirs():
            first, ridge = timed(lambda: KernelRidge(alpha=1.0, kernel="rbf", gamma=0.05).fit(d.x, targets))
            second, found = timed(lambda: ridge.predict(points))
            process = GaussianProcessRegressor(RBF(10**0.5), alpha=0.1, optimizer=None)
            third, process = timed(lambda: process.fit(d.x, targets))
            fourth, (_, deviations) = timed(lambda: process.predict(points, return_std=True))
            return [first, second, third, fourth], np.concatenate([found, deviations])

        def mine(result, threads):
            times, words = ours(program, "every-kernel", threads, d.x.shape[1], matrix(d.x), vector(targets), matrix(points))
            return times, close(floats(words), result, 1e-8)
        return ["KernelRidge fit", "KernelRidge predict", "GaussianProcessRegressor fit", "GaussianProcessRegressor deviations"], theirs, mine

    def judging(d, program):
        folds = KFold(5)

        def theirs():
            first, text = timed(lambda: classification_report(d.classes, d.guess))
            second, search = timed(lambda: RidgeCV(alphas=[0.1, 1.0, 10.0], store_cv_results=True).fit(d.x, d.y))
            third, curve = timed(lambda: learning_curve(Ridge(), d.x, d.y, cv=folds, scoring="r2"))
            return [first, second, third], (text, np.concatenate([search.cv_results_.mean(axis=0), search.coef_, curve[2].mean(axis=1)]))

        def mine(result, threads):
            sizes = np.unique((np.linspace(0.1, 1.0, 5) * len(next(folds.split(d.x))[0])).astype(int))
            times, words = ours(program, "every-judge", threads, classes, d.x.shape[1], matrix(d.x), vector(d.y), counts(d.classes),
                                counts(d.guess), counts(sizes))
            assert bytes(int(byte) for byte in words[0].split(",")).decode() == result[0]
            return times, close(floats(words[1:]), result[1], 1e-8)
        return ["classification_report", "RidgeCV of 3 penalties", "learning_curve of 5 sizes and 5 folds"], theirs, mine

    tools["OPERATIONS"][kernel_regression] = 10_000
    tools["THREADED"].add(kernel_regression)
    many = {judging, discriminant, baseline, category_bayes, center}
    tools["OPERATIONS"].update({one: 100_000 for one in many})
    tools["THREADED"].update({judging, discriminant, category_bayes, center})
