"""Mixtures of normal distributions, against scikit-learn's `GaussianMixture` from the same seeds."""

import math
import warnings

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from harness import SPECIAL, close, floats, matrix, run, to_word

DATA = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "diabetes": load_diabetes, "digits": load_digits}


def request(rows, parts, full=True, points=None, rounds=100, tolerance=1e-3, starts=1, ridge=1e-6, seed=0, threads=2, width=None):
    width = len(rows[0]) if width is None else width
    return (f"mixture {parts} {int(full)} {rounds} {to_word(tolerance)} {starts} {to_word(ridge)} {seed} {threads} {width} {matrix(rows)} "
            f"{matrix(rows if points is None else points)}")


def parted(line, parts, full, width, points):
    """The numbers of an answer, with whole covariances."""
    line = line.split()
    words = floats(" ".join(line[:-points]))
    out = {"measure": words[0], "bic": words[1], "aic": words[2], "score": words[3], "shares": [], "centers": [], "covariances": []}
    at = 4
    for _ in range(parts):
        out["shares"].append(words[at])
        out["centers"].append(words[at + 1:at + 1 + width])
        at += 1 + width
        if full:
            whole = np.zeros((width, width))
            whole[np.tril_indices(width)] = words[at:at + width * (width + 1) // 2]
            out["covariances"].append(whole + np.tril(whole, -1).T)
            at += width * (width + 1) // 2
        else:
            out["covariances"].append(words[at:at + width])
            at += width
    out["logs"], at = words[at:at + points], at + points
    out["chances"], at = words[at:at + points * parts].reshape(points, parts), at + points * parts
    out["found"] = np.array([int(word) for word in line[-points:]])
    assert at == len(words)
    return out


def check(line, model, points, rtol):
    full = model.covariance_type == "full"
    ours = parted(line, model.n_components, full, points.shape[1], len(points))
    scale = np.abs(model.covariances_).max()
    close(ours["measure"], model.lower_bound_, rtol=rtol, atol=rtol)
    close(ours["shares"], model.weights_, rtol=rtol, atol=1e-12)
    close(np.array(ours["centers"]), model.means_, rtol=rtol, atol=rtol * math.sqrt(scale))
    close(np.array(ours["covariances"]), model.covariances_, rtol=rtol, atol=rtol * scale)
    close(ours["logs"], model.score_samples(points), rtol=rtol, atol=rtol)
    close(ours["score"], model.score(points), rtol=rtol, atol=rtol)
    close(ours["bic"], model.bic(points), rtol=rtol, atol=rtol * len(points))
    close(ours["aic"], model.aic(points), rtol=rtol, atol=rtol * len(points))
    there = model.predict_proba(points)
    close(ours["chances"], there, atol=rtol * 100, rtol=0)
    sure = np.diff(np.sort(there, axis=1)[:, -2:], axis=1).ravel() > 1e-3 if there.shape[1] > 1 else np.ones(len(points), dtype=bool)
    assert (ours["found"][sure] == there.argmax(axis=1)[sure]).all()


def fitted(rows, parts, full, **more):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianMixture(parts, covariance_type="full" if full else "diag", **more).fit(rows)


@pytest.mark.parametrize("full", [True, False])
def test_random_tables(full):
    requests, models, ended = [], [], 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        parts, width = int(rng.integers(1, 5)), int(rng.integers(1, 7))
        centers = rng.normal(size=(parts, width)) * 6
        rows = rng.normal(size=(int(rng.integers(60, 700)), width)) @ rng.normal(size=(width, width))
        rows = (rows + centers[rng.integers(0, parts, len(rows))]) * 10.0 ** rng.integers(-1, 3) + rng.choice([0, 100])
        points = np.vstack([rows[:50], rng.normal(size=(20, width)) * 5])
        requests.append(request(rows, parts, full, points, seed=seed, threads=1 + seed % 4))
        models.append((fitted(rows, parts, full, random_state=seed), points))
    for line, (model, points) in zip(run(requests), models):
        assert (line != "none") == model.converged_
        if model.converged_:
            check(line, model, points, 1e-6)
            ended += 1
    assert ended > 50


@pytest.mark.parametrize("full", [True, False])
def test_the_best_of_several_runs(full):
    """scikit-learn may keep a run that didn't end. So this compares where all runs do."""
    requests, models = [], []
    for seed in range(15):
        rng = np.random.default_rng(seed)
        rows = rng.normal(size=(300, 3)) + rng.normal(size=(5, 3))[rng.integers(0, 5, 300)] * 3
        requests.append(request(rows, 4, full, starts=4, seed=seed, tolerance=1e-2, rounds=400))
        models.append((fitted(rows, 4, full, random_state=seed, n_init=4, tol=1e-2, max_iter=400), rows))
    for line, (model, rows) in zip(run(requests), models):
        # Runs may end at the same mixture, with its parts in another order. Which of them is better is up to rounding.
        shares = parted(line, 4, full, 3, len(rows))["shares"]
        order = [int(np.abs(model.weights_ - share).argmin()) for share in shares]
        assert sorted(order) == [0, 1, 2, 3]
        for name in ("weights_", "means_", "covariances_", "precisions_cholesky_"):
            setattr(model, name, getattr(model, name)[order])
        check(line, model, rows, 1e-6)


@pytest.mark.parametrize("name", DATA)
@pytest.mark.parametrize("full", [True, False])
def test_real_data(name, full):
    rows = StandardScaler().fit_transform(DATA[name](return_X_y=True)[0])
    # The digits have columns that are always the same, so their covariances need more on the diagonal.
    ridge = 1e-1 if name == "digits" else 1e-3
    model = fitted(rows, 3, full, random_state=1, reg_covar=ridge, max_iter=300)
    assert model.converged_
    answers = run([request(rows, 3, full, seed=1, ridge=ridge, threads=threads, rounds=300) for threads in (1, 2, 5)])
    assert answers[0] == answers[1] == answers[2]
    check(answers[0], model, rows, 1e-6)


def test_by_the_definition():
    """The answers from the parts by the density's formula, and one more round by the plain sums gives about the same parts."""
    rng = np.random.default_rng(3)
    rows = np.vstack([rng.normal(size=(150, 2)), rng.normal(size=(100, 2)) @ [[1, 2], [0, 1]] + [6, 1]])
    ours = parted(run([request(rows, 2, tolerance=1e-10, rounds=1000)])[0], 2, True, 2, 250)
    densities = np.stack([w * multivariate_normal(c, v).pdf(rows) for w, c, v in zip(ours["shares"], ours["centers"], ours["covariances"])], axis=1)
    close(ours["logs"], np.log(densities.sum(axis=1)), rtol=1e-11)
    chances = densities / densities.sum(axis=1, keepdims=True)
    close(ours["chances"], chances, rtol=1e-9, atol=1e-14)
    for k in range(2):
        center = chances[:, k] @ rows / chances[:, k].sum()
        close(center, ours["centers"][k], rtol=1e-4)
        close(((rows - center).T * chances[:, k]) @ (rows - center) / chances[:, k].sum() + 1e-6 * np.eye(2), ours["covariances"][k], rtol=1e-4)


def test_what_has_no_answer():
    rows = np.random.default_rng(0).normal(size=(20, 2))
    holes = rows.copy()
    holes[3, 1] = math.nan
    wide = rows.copy()
    wide[3, 1] = math.inf
    constant = np.ones((20, 2))
    assert run([
        request(rows, 0), request(rows[:2], 3), request([], 1, width=2), request([[]] * 4, 1, width=0), request(rows, 2, rounds=0),
        request(rows, 2, rounds=1), request(rows, 2, tolerance=0.0, rounds=3), request(holes, 2), request(wide, 2), request(constant, 1, ridge=0.0),
        request(constant, 1, False, ridge=0.0), request(rows, 1, tolerance=math.nan),
    ]) == ["none"] * 12
    # A little on the diagonal makes points out of parts, which is fine.
    ours = parted(run([request(constant, 1)])[0], 1, True, 2, 20)
    close(ours["covariances"][0], np.eye(2) * 1e-6, rtol=1e-6, atol=1e-15)


def test_wild_numbers_and_short_rows():
    rng = np.random.default_rng(1)
    lines = run([request(rng.choice(SPECIAL, size=(9, 2)), 1 + seed % 3, seed % 2 == 0, seed=seed) for seed in range(40)])
    assert all(line == "none" or len(line.split()) > 9 for line in lines)
    rows = rng.normal(size=(50, 2))
    short = [list(row) for row in rows]
    rows[:5, 1] = 0
    for i in range(5):
        short[i] = short[i][:1]
    one, two = run([request(short, 2, width=2), request(rows, 2)])
    assert one == two
