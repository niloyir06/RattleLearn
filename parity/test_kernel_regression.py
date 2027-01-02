"""Curves made of kernels, against `KernelRidge` and `GaussianProcessRegressor` without its search for the kernel's numbers."""

import math

import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct
from sklearn.kernel_ridge import KernelRidge

from harness import close, floats, matrix, run, to_word, vector

KERNELS = {"linear": ("0", {"kernel": "linear"}), "rbf": (f"1 {to_word(0.3)}", {"kernel": "rbf", "gamma": 0.3}),
           "poly": (f"2 {to_word(0.5)} {to_word(1.0)} 3", {"kernel": "poly", "gamma": 0.5, "coef0": 1.0, "degree": 3})}


def ridge(rows, targets, points, kernel="1 " + to_word(0.3), alpha=1.0, weights=(), threads=1, width=None):
    width = np.shape(rows)[1] if width is None else width
    return f"every-ridge {kernel} {to_word(alpha)} {threads} {width} {matrix(rows)} {vector(targets)} {vector(weights)} {matrix(points)}"


def process(rows, targets, points, gamma=0.3, height=1.0, noise=1e-10, normalize=False, threads=1, width=None, kernel=None):
    width = np.shape(rows)[1] if width is None else width
    kernel = f"1 {to_word(gamma)}" if kernel is None else kernel
    return (f"every-process {kernel} {to_word(height)} {to_word(noise)} {int(normalize)} {threads} {width} "
            f"{matrix(rows)} {vector(targets)} {matrix(points)}")


@pytest.mark.parametrize("name", KERNELS)
def test_ridge(name):
    rng = np.random.default_rng(1)
    word, settings = KERNELS[name]
    requests, expected = [], []
    for round in range(60):
        size, width, alpha = int(rng.integers(1, 90)), int(rng.integers(1, 7)), float(rng.choice([1.0, 0.1, 10.0, 1e-3]))
        rows, points = rng.normal(size=(size, width)), rng.normal(size=(9, width))
        targets = np.sin(rows[:, 0]) + 0.1 * rng.normal(size=size)
        weights = rng.choice([0.0, 0.5, 1.0, 3.0], size=size) + 0.0 if round % 2 else None
        if weights is not None:
            weights[0] = 1.0
        requests.append(ridge(rows, targets, points, word, alpha, () if weights is None else weights))
        expected.append(KernelRidge(alpha=alpha, **settings).fit(rows, targets, weights).predict(points))
    for line, wanted in zip(run(requests), expected):
        close(floats(line), wanted, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("threads", [1, 3])
def test_diabetes(threads):
    x, y = load_diabetes(return_X_y=True)
    x = x / x.std(axis=0)
    line = run([ridge(x, y, x, alpha=0.5, kernel="1 " + to_word(0.05), threads=threads)])[0]
    close(floats(line), KernelRidge(alpha=0.5, kernel="rbf", gamma=0.05).fit(x, y).predict(x), rtol=1e-10)
    for normalize in (False, True):
        line = run([process(x, y, x[:50] + 0.1, 0.05, 2.0, 0.5, normalize, threads)])[0]
        check(line, GaussianProcessRegressor(ConstantKernel(2.0) * RBF(10**0.5), alpha=0.5, optimizer=None, normalize_y=normalize).fit(x, y), x[:50] + 0.1, 1e-9)


def test_threads_give_the_same():
    """Few points are shared out too if each takes long enough."""
    rng = np.random.default_rng(8)
    rows = rng.normal(size=(400, 5))
    targets = np.sin(rows[:, 0])
    for count in (0, 1, 2, 3, 5, 48, 301):
        points = rng.normal(size=(count, 5))
        for made in (lambda threads: ridge(rows, targets, points, threads=threads), lambda threads: process(rows, targets, points, noise=0.1, threads=threads)):
            lines = run([made(threads) for threads in (1, 2, 3, 4, 9)])
            assert lines[0] != "none" and len(set(lines)) == 1


def check(line, model, points, rtol):
    likelihood, answers, deviations = map(floats, line.split(" | "))
    wanted, spreads = model.predict(points, return_std=True)
    close(likelihood, [model.log_marginal_likelihood_value_], rtol=rtol, atol=rtol)
    close(answers, wanted, rtol=rtol, atol=rtol * max(1, np.abs(wanted).max()))
    close(deviations**2, spreads**2, rtol=rtol, atol=1e-9 * max(1, (spreads**2).max()))


def test_process():
    rng = np.random.default_rng(2)
    requests, models = [], []
    for _ in range(80):
        size, width = int(rng.integers(1, 70)), int(rng.integers(1, 5))
        rows, points = rng.normal(size=(size, width)), rng.normal(size=(8, width))
        points[0] = rows[0]  # Here the curve is nearly sure.
        targets = np.cos(rows[:, 0]) + 0.1 * rng.normal(size=size)
        length, height, noise = float(rng.choice([0.5, 1.0, 2.0])), float(rng.choice([1.0, 0.3, 4.0])), float(rng.choice([1e-2, 0.1, 1.0]))
        normalize = bool(rng.integers(0, 2))
        requests.append(process(rows, targets, points, 0.5 / length**2, height, noise, normalize))
        models.append((GaussianProcessRegressor(ConstantKernel(height) * RBF(length), alpha=noise, optimizer=None, normalize_y=normalize).fit(rows, targets), points))
    for line, (model, points) in zip(run(requests), models):
        check(line, model, points, 1e-8)


def test_other_process():
    """A line: `DotProduct` with nothing added."""
    rng = np.random.default_rng(3)
    rows, points = rng.normal(size=(30, 3)), rng.normal(size=(8, 3))
    targets = rows @ [1.0, 2.0, 0.0] + 0.1 * rng.normal(size=30)
    line = run([process(rows, targets, points, kernel="0", noise=0.1)])[0]
    check(line, GaussianProcessRegressor(DotProduct(0.0, sigma_0_bounds="fixed"), alpha=0.1, optimizer=None).fit(rows, targets), points, 1e-8)


def test_exact_process():
    """With almost no noise the curve goes through the points."""
    x = np.linspace(0, 5, 8)[:, None]
    likelihood, answers, deviations = run([process(x, np.sin(x[:, 0]), x, 0.5)])[0].split(" | ")
    close(floats(answers), np.sin(x[:, 0]), rtol=1e-7, atol=1e-8)
    assert floats(deviations).max() < 1e-4
    model = GaussianProcessRegressor(RBF(1.0), optimizer=None).fit(x, np.sin(x[:, 0]))
    close(floats(likelihood), [model.log_marginal_likelihood_value_], rtol=1e-6)


def test_odd_data():
    constant = process([[1.0], [2.0]], [3.0, 3.0], [[1.5]], normalize=True)  # Targets that don't differ.
    assert floats(run([constant])[0].split(" | ")[1])[0] == 3.0
    short, long = ridge([[1.0, 2.0], [3.0]], [1.0, 2.0], [[1.0]], width=2), ridge([[1.0, 2.0], [3.0, 0.0]], [1.0, 2.0], [[1.0, 0.0]])
    assert run([short])[0] == run([long])[0]  # A missing item is 0.


def test_nothing():
    good, targets = np.array([[0.0], [1.0]]), [0.0, 1.0]
    for request in (ridge, process):
        lines = [request(good, [1.0], good), request(np.zeros((0, 1)), [], good)]
        lines += [request([[0.0], [bad]], targets, good) for bad in (math.nan, math.inf)] + [request(good, [0.0, bad], good) for bad in (math.nan, math.inf)]
        assert run(lines) == ["none"] * len(lines)
    twice = np.array([[1.0], [1.0]])  # The same row twice, and nothing added: scikit-learn's ridge then takes least squares.
    lines = [ridge(twice, targets, good, alpha=0.0), process(twice, targets, good, noise=0.0)]
    lines += [ridge(good, targets, good, alpha=bad) for bad in (-1.0, math.nan, math.inf)] + [process(good, targets, good, noise=bad) for bad in (-1.0, math.nan)]
    lines += [process(good, targets, good, height=bad) for bad in (-1.0, math.nan)]
    lines += [ridge(good, targets, good, weights=weights) for weights in ([1.0], [0.0, 0.0], [1.0, -1.0], [1.0, math.nan])]
    assert run(lines) == ["none"] * len(lines)
