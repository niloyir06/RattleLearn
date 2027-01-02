"""Timings for choosing columns, more ways to change them, mixtures, outliers and generalized linear models."""

import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import BaggingClassifier, IsolationForest, RandomForestClassifier, StackingClassifier
from sklearn.feature_selection import VarianceThreshold, chi2, f_classif, f_regression
from sklearn.impute import KNNImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import GammaRegressor, HuberRegressor, PoissonRegressor, QuantileRegressor, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import KBinsDiscretizer, PowerTransformer, QuantileTransformer, TargetEncoder
from sklearn.tree import DecisionTreeClassifier

from harness import counts, matrix, vector

warnings.filterwarnings("ignore", message="`TargetEncoder")


def add(tools):
    """Adds the operations of this file to those of `speed.py`, whose names are in `tools`."""
    timed, ours, close, floats, classes = (tools[name] for name in ("timed", "ours", "close", "floats", "CLASSES"))

    def choosing(d, program):
        counted = np.random.default_rng(d.n).poisson(2.0, size=d.x.shape).astype(float)

        def theirs():
            first, _ = timed(lambda: VarianceThreshold().fit(d.x))
            second, ratios = timed(lambda: f_classif(d.x, d.classes)[0])
            third, lines = timed(lambda: f_regression(d.x, d.y)[0])
            fourth, gaps = timed(lambda: chi2(counted, d.classes)[0])
            return [first, second, third, fourth], np.concatenate([d.x[0], ratios, lines, gaps])

        def mine(result, threads):
            times, words = ours(program, "choosing", threads, classes, d.x.shape[1], matrix(d.x), matrix(counted), counts(d.classes), vector(d.y))
            return times, close(floats(words), result)
        return ["VarianceThreshold fit", "f_classif", "f_regression", "chi2"], theirs, mine

    def gains(d, program):
        tries = int(np.sqrt(d.x.shape[1]))

        def theirs(jobs):
            fit, model = timed(lambda: RandomForestClassifier(100, random_state=0, n_jobs=jobs).fit(d.x, d.classes))
            use, found = timed(lambda: model.feature_importances_)
            return [fit, use, fit + use], found

        def mine(result, threads):
            times, words = ours(program, "gains", threads, classes, d.x.shape[1], 100, tries, matrix(d.x), counts(d.classes))
            later, learned = floats(words).reshape(2, -1)
            assert np.allclose(later, learned, rtol=1e-6, atol=1e-9)
            far = np.abs(later - result).max()
            assert far < 0.05, far
            return times, f"at most {far:.3f} apart"
        return ["RandomForestClassifier (100) fit", "feature_importances_", "both at once"], theirs, mine

    def shared(d, program):
        strengths = [10 ** (i * 0.5 - 5) for i in range(20)]
        tree = DecisionTreeClassifier(max_depth=6)
        # The same folds as in the library, which are the rows in turn.
        folds = KFold(5)

        def theirs(jobs):
            ridge = GridSearchCV(Ridge(), {"alpha": strengths}, scoring="neg_mean_squared_error", cv=folds, n_jobs=jobs)
            work = [
                lambda: ridge.fit(d.x, d.y),
                lambda: cross_val_score(tree, d.x, d.two, cv=folds, n_jobs=jobs),
                lambda: BaggingClassifier(tree, 20, random_state=0, n_jobs=jobs).fit(d.x, d.two),
                lambda: StackingClassifier([("tree", tree)], GaussianNB(), n_jobs=jobs).fit(d.x, d.two),
                lambda: CalibratedClassifierCV(tree, method="isotonic", cv=5, n_jobs=jobs).fit(d.x, d.two),
            ]
            times = [timed(one)[0] for one in work]
            model = tree.fit(d.x, d.two)
            times.append(timed(lambda: permutation_importance(model, d.x, d.two, n_repeats=5, random_state=0, n_jobs=jobs))[0])
            return times, -ridge.cv_results_["mean_test_score"]

        def mine(result, threads):
            times, words = ours(program, "shared", threads, d.x.shape[1], matrix(d.x), counts(d.two), vector(d.y))
            return times, close(floats(words)[:20], result, 1e-4)
        names = [
            "GridSearchCV, Ridge, 20 strengths, 5 folds, fit", "cross_val_score, tree, 5 folds", "BaggingClassifier, 20 trees, fit",
            "StackingClassifier, tree, 5 folds, fit", "CalibratedClassifierCV, tree, isotonic, 5 folds, fit", "permutation_importance, tree, 5 repeats",
        ]
        return names, theirs, mine

    def shaping(d, program):
        ways = [
            QuantileTransformer(subsample=None, n_quantiles=min(d.n, 1000)), QuantileTransformer(subsample=None, n_quantiles=min(d.n, 1000), output_distribution="normal"),
            KBinsDiscretizer(5, encode="ordinal", subsample=None), PowerTransformer(),
        ]

        def theirs():
            times, last = [], []
            for way in ways:
                fit, model = timed(lambda: way.fit(d.x))
                use, there = timed(lambda: model.transform(d.x))
                times += [fit, use]
                last.append(there[-1])
            return times, np.concatenate(last)

        def mine(result, threads):
            times, words = ours(program, "shaping", threads, d.x.shape[1], matrix(d.x))
            return times, close(floats(words), result, 1e-6)
        names = ["QuantileTransformer", "QuantileTransformer (normal)", "KBinsDiscretizer", "PowerTransformer"]
        return [f"{name} {part}" for name in names for part in ("fit", "transform")], theirs, mine

    def undoing(d, program):
        count = min(1000, d.n)
        ways = [QuantileTransformer(n_quantiles=count, subsample=None), QuantileTransformer(n_quantiles=count, output_distribution="normal", subsample=None), PowerTransformer()]

        def theirs():
            times, middle = [], []
            for way in ways:
                there = way.fit_transform(d.x)
                back, rows = timed(lambda: way.inverse_transform(there))
                times.append(back)
                middle.append(rows[d.n // 2])
            return times, np.concatenate(middle)

        def mine(result, threads):
            times, words = ours(program, "undoing", threads, d.x.shape[1], matrix(d.x))
            return times, close(floats(words), result, 1e-5)
        names = ["QuantileTransformer", "QuantileTransformer (normal)", "PowerTransformer"]
        return [f"{name} inverse_transform" for name in names], theirs, mine

    def encoding(d, program):
        codes = np.random.default_rng(d.n).integers(0, 50, (d.n, 5)).astype(float)

        def theirs():
            way = TargetEncoder(target_type="continuous", cv=5, random_state=0)
            fit, there = timed(lambda: way.fit_transform(codes, d.y))
            use, later = timed(lambda: way.transform(codes))
            return [fit, use], np.concatenate([there[-1], later[0]])

        def mine(result, threads):
            times, words = ours(program, "encoding", threads, 5, matrix(codes), vector(d.y))
            return times, close(floats(words), result)
        return ["TargetEncoder fit_transform", "TargetEncoder transform"], theirs, mine

    def near_fill(d, program):
        holes = d.x.copy()
        holes[np.random.default_rng(d.n).random(d.x.shape) < 0.05] = np.nan

        def theirs():
            fit, model = timed(lambda: KNNImputer().fit(holes))
            use, there = timed(lambda: model.transform(holes))
            return [fit, use], there[:100].ravel()

        def mine(result, threads):
            times, words = ours(program, "near-fill", threads, d.x.shape[1], matrix(holes))
            return times, close(floats(words), result)
        return ["KNNImputer fit", "KNNImputer transform"], theirs, mine

    def mixing(d, program, full=True):
        rng = np.random.default_rng(d.n)
        width = min(d.x.shape[1], 10)
        rows = rng.normal(size=(d.n, width)) @ rng.normal(size=(width, width)) + 4 * rng.normal(size=(5, width))[rng.integers(0, 5, d.n)]
        name = "full" if full else "diagonal"

        def theirs():
            settings = GaussianMixture(5, covariance_type="full" if full else "diag", random_state=0)
            fit, model = timed(lambda: settings.fit(rows))
            assert model.converged_
            use, there = timed(lambda: model.predict_proba(rows))
            return [fit, use], np.concatenate([[model.lower_bound_], there[:100].ravel()])

        def mine(result, threads):
            times, words = ours(program, "mixing", threads, int(full), width, matrix(rows))
            return times, np.allclose(floats(words), result, rtol=1e-6, atol=1e-6)
        return [f"GaussianMixture {name} fit", f"GaussianMixture {name} predict_proba"], theirs, mine

    def mixing_diagonal(d, program):
        return mixing(d, program, False)

    def isolating(d, program):
        def theirs():
            fit, model = timed(lambda: IsolationForest(random_state=0).fit(d.x))
            use, scores = timed(lambda: model.score_samples(d.x))
            return [fit, use], -scores

        def mine(result, threads):
            times, words = ours(program, "isolating", threads, d.x.shape[1], matrix(d.x))
            # Another source of random numbers makes other trees, so the scores are only alike.
            return times, "alike" if np.abs(floats(words) - result).mean() < 0.03 else "different"
        return ["IsolationForest fit", "IsolationForest score_samples"], theirs, mine

    def local(d, program):
        rows = d.x[:, :5]

        def theirs():
            fit, model = timed(lambda: LocalOutlierFactor().fit(rows))
            new = LocalOutlierFactor(novelty=True).fit(rows)
            use, scores = timed(lambda: new.score_samples(rows))
            return [fit, use], -np.concatenate([model.negative_outlier_factor_, scores])

        def mine(result, threads):
            times, words = ours(program, "local", threads, matrix(rows))
            return times, close(floats(words), result)
        return ["LocalOutlierFactor fit", "LocalOutlierFactor score_samples"], theirs, mine

    def curves(d, program, power=1):
        rng = np.random.default_rng(d.n)
        means = np.exp(1 + d.x @ rng.normal(size=d.x.shape[1]) * 0.5 / np.sqrt(d.x.shape[1]))
        targets = rng.poisson(means).astype(float) if power == 1 else rng.gamma(2.0, means)
        kind = PoissonRegressor if power == 1 else GammaRegressor

        def theirs():
            fit, model = timed(lambda: kind().fit(d.x, targets))
            use, _ = timed(lambda: model.predict(d.x))
            return [fit, use], model.coef_

        def mine(result, threads):
            times, words = ours(program, "generalized", threads, d.x.shape[1], power, matrix(d.x), vector(targets))
            # Both stop at a slope of 1e-4.
            return times, np.allclose(floats(words), result, atol=1e-3)
        return [f"{kind.__name__} fit", f"{kind.__name__} predict"], theirs, mine

    def curves_gamma(d, program):
        return curves(d, program, 2)

    def steady(d, program):
        rng = np.random.default_rng(d.n)
        targets = d.x @ rng.normal(size=d.x.shape[1]) + rng.standard_t(2, size=d.n)

        def theirs():
            fit, model = timed(lambda: HuberRegressor(max_iter=1000).fit(d.x, targets))
            return [fit], model.coef_

        def mine(result, threads):
            times, words = ours(program, "steady", threads, d.x.shape[1], matrix(d.x), vector(targets))
            return times, np.allclose(floats(words), result, atol=1e-3)
        return ["HuberRegressor fit"], theirs, mine

    def quantiles(d, program):
        rng = np.random.default_rng(d.n)
        targets = d.x @ rng.normal(size=d.x.shape[1]) + rng.standard_t(2, size=d.n)

        def theirs():
            fit, model = timed(lambda: QuantileRegressor(quantile=0.8, alpha=0.01).fit(d.x, targets))
            return [fit], model.coef_

        def mine(result, threads):
            times, words = ours(program, "quantiles", threads, d.x.shape[1], matrix(d.x), vector(targets))
            # The loss is flat near its least value: with 10,000 rows of 100 columns, weights 2e-5 apart had losses 5e-12 apart.
            return times, np.allclose(floats(words), result, atol=1e-4)
        return ["QuantileRegressor fit"], theirs, mine

    def directions(d, program):
        # Texts of about 50 different words, of 30 topics.
        rng = np.random.default_rng(d.n)
        width, size = 5000, len(d.x)
        topics = rng.gamma(0.3, size=(30, width)) / np.arange(1, width + 1)
        topics /= topics.sum(axis=1, keepdims=True)
        drawn = [np.unique(rng.choice(width, 70, p=rng.dirichlet(np.full(30, 0.1)) @ topics)) for _ in range(size)]
        table = csr_matrix((rng.random(sum(map(len, drawn))) + 0.5, np.concatenate(drawn), np.cumsum([0, *map(len, drawn)])), (size, width))

        def theirs():
            fit, model = timed(lambda: TruncatedSVD(50, random_state=0).fit(table))
            change, _ = timed(lambda: model.transform(table))
            return [fit, change], TruncatedSVD(50, algorithm="arpack").fit(table).singular_values_

        def mine(result, threads):
            times, words = ours(
                program, "directions", threads, 50, width, counts(np.diff(table.indptr)), counts(table.indices), vector(table.data))
            return times, close(floats(words), result)
        return ["TruncatedSVD fit", "TruncatedSVD transform"], theirs, mine

    many = {choosing, gains, shared, shaping, undoing, encoding, near_fill, mixing, mixing_diagonal, isolating, local, curves, curves_gamma, steady, quantiles, directions}
    tools["OPERATIONS"].update({one: 100_000 for one in many})
    tools["OPERATIONS"].update({near_fill: 10_000})
    tools["THREADED"].update(many)
    tools["JOBS"].update({gains, shared})
