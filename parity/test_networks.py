"""Neural networks, against scikit-learn's weights for the same seed, and against slopes from differences."""

import math
import warnings

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import PredefinedSplit, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from harness import close, counts, floats, matrix, run, to_word, vector

ACTIVATIONS = ["identity", "logistic", "tanh", "relu"]


def told(hidden=(100,), activation="relu", solver="adam", learning_rate_init=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8,
         momentum=0.9, nesterovs_momentum=True, learning_rate="constant", power_t=0.5, alpha=1e-4, batch_size=200, max_iter=200, tol=1e-4,
         n_iter_no_change=10, shuffle=True, one_held_of=0, random_state=0, threads=1, memory=10, least=2.220446049250313e-09):
    if solver == "adam":
        words = f"0 {to_word(learning_rate_init)} {to_word(beta_1)} {to_word(beta_2)} {to_word(epsilon)}"
    elif solver == "lbfgs":
        words = f"2 {memory} {to_word(least)}"
    else:
        schedule = {"constant": "0", "invscaling": f"1 {to_word(power_t)}", "adaptive": "2"}[learning_rate]
        words = f"1 {to_word(learning_rate_init)} {to_word(momentum)} {int(nesterovs_momentum)} {schedule}"
    return (f"{counts(hidden)} {ACTIVATIONS.index(activation)} {words} {to_word(alpha)} {batch_size} {max_iter} {to_word(tol)} {n_iter_no_change} "
            f"{int(shuffle)} {one_held_of} {random_state} {threads}")


def request(kind, x, y, points, classes=None, weights=(), width=None, **options):
    settings = told(**options)
    width = np.shape(x)[1] if width is None else width
    if kind == "classes":
        classes = int(max(y)) + 1 if classes is None else classes
        return f"net-classes {settings} {classes} {width} {matrix(x)} {counts(y)} {vector(weights)} {matrix(points)}"
    if kind == "numbers":
        return f"net-numbers {settings} {width} {matrix(x)} {vector(y)} {vector(weights)} {matrix(points)}"
    return f"net-many {settings} {np.shape(y)[1]} {width} {matrix(x)} {matrix(y)} {matrix(points)}"


def parts(line):
    return [part.strip() for part in line.split("|")]


def theirs(kind, x, y, hidden=(100,), one_held_of=0, weights=(), threads=1, **options):
    make = MLPClassifier if kind == "classes" else MLPRegressor
    if one_held_of:
        options.update(early_stopping=True, validation_fraction=1 / one_held_of)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        options = {"random_state": 0, "max_iter": 200, **options}
        model = make(hidden_layer_sizes=hidden, **options)
        return model.fit(x, y, sample_weight=np.asarray(weights, dtype=float)) if len(weights) else model.fit(x, y)


def all_weights(model):
    return np.concatenate([part for coefs, bases in zip(model.coefs_, model.intercepts_) for part in (coefs.T.ravel(), bases)])


def compare(kind, x, y, points, rtol=1e-7, atol=1e-9, **options):
    """The weights, the losses and the answers are the same up to rounding, which grows from round to round."""
    model = theirs(kind, x, y, **options)
    line = parts(run([request(kind, x, y, points, **options)])[0])
    assert line[0] != "none"
    converged, losses, scores, weights = line[:4]
    assert len(floats(losses)) == model.n_iter_
    close(floats(losses), model.loss_curve_, rtol, atol)
    if options.get("one_held_of"):
        close(floats(scores), model.validation_scores_, rtol, atol)
    else:
        assert scores == ""
    close(floats(weights), all_weights(model), rtol, atol)
    if kind == "classes":
        assert [int(word) for word in line[4].split()] == list(model.predict(points))
        close(floats(line[5]), model.predict_proba(points).ravel(), rtol, atol)
        assert line[6] == "true"
    else:
        close(floats(line[4]), model.predict(points).ravel(), rtol, 1e-7)
    return model, converged == "1"


def blobs(seed, size, width, classes):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, classes, size=size)
    y[:classes] = np.arange(classes)
    return rng.normal(size=(classes, width))[y] + rng.normal(size=(size, width)), y


def curve(seed, size, width):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(size, width))
    return x, np.sin(x[:, 0]) + x @ rng.normal(size=width) + 0.1 * rng.normal(size=size)


def test_defaults_are_those_of_scikit_learn():
    line = run([f"net-default {counts([100])}"])[0].split()
    model = MLPClassifier()
    same = [model.learning_rate_init, model.beta_1, model.beta_2, model.epsilon, model.alpha, model.tol]
    assert line[:6] == [to_word(value) for value in same]
    assert [int(word) for word in line[6:]] == [200, model.max_iter, model.n_iter_no_change, 0, 1]


@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("rounds", [1, 5, 50])
def test_weights_are_scikit_learns(activation, rounds):
    x, y = blobs(1, 230, 7, 4)
    compare("classes", x, y, x[:20], hidden=(13,), activation=activation, max_iter=rounds, batch_size=50, random_state=3)
    x, y = curve(2, 230, 5)
    compare("numbers", x, y, x[:20], hidden=(13,), activation=activation, max_iter=rounds, batch_size=50, random_state=4)


@pytest.mark.parametrize("hidden", [(), (1,), (8, 5), (9, 3, 6), (16, 16, 16, 16)])
@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_layers(hidden, activation):
    for classes in (2, 3):
        x, y = blobs(5, 150, 6, classes)
        compare("classes", x, y, x[:9], hidden=hidden, activation=activation, max_iter=8, batch_size=32, random_state=classes)
    x, y = curve(6, 150, 6)
    compare("numbers", x, y, x[:9], hidden=hidden, activation=activation, max_iter=8, batch_size=32)


@pytest.mark.parametrize("options", [
    dict(learning_rate_init=0.01),
    dict(learning_rate_init=0.01, nesterovs_momentum=False),
    dict(learning_rate_init=0.01, momentum=0.0),
    dict(learning_rate_init=0.05, learning_rate="invscaling", power_t=0.3),
    dict(learning_rate_init=0.02, learning_rate="adaptive", tol=0.01, n_iter_no_change=2, max_iter=60),
])
def test_gradient_descent(options):
    options = {"max_iter": 12, **options}
    x, y = blobs(7, 160, 5, 3)
    compare("classes", x, y, x[:9], hidden=(10,), solver="sgd", batch_size=40, activation="tanh", **options)
    x, y = curve(8, 160, 5)
    compare("numbers", x, y, x[:9], hidden=(10,), solver="sgd", batch_size=40, activation="tanh", **options)


@pytest.mark.parametrize("options", [
    dict(alpha=0.0), dict(alpha=3.0), dict(shuffle=False), dict(batch_size=1, max_iter=2), dict(batch_size=1000), dict(batch_size=77),
    dict(beta_1=0.5, beta_2=0.7, epsilon=1e-3), dict(learning_rate_init=0.1), dict(random_state=4294967295),
])
def test_settings(options):
    options = {"max_iter": 6, "batch_size": 64, **options}
    x, y = blobs(9, 200, 4, 3)
    compare("classes", x, y, x[:9], hidden=(11,), **options)
    x, y = curve(10, 200, 4)
    compare("numbers", x, y, x[:9], hidden=(11,), **options)


@pytest.mark.parametrize("solver", ["adam", "sgd"])
def test_stops_when_scikit_learn_stops(solver):
    for seed, tol, patience in ((0, 0.01, 3), (1, 0.003, 5), (2, 0.05, 1)):
        x, y = blobs(seed, 180, 5, 3)
        options = dict(hidden=(12,), solver=solver, learning_rate_init=0.01, batch_size=60, tol=tol, n_iter_no_change=patience, max_iter=300)
        model, converged = compare("classes", x, y, x[:9], rtol=1e-5, atol=1e-7, **options)
        assert converged and model.n_iter_ < 300


def test_early_stopping():
    """With two classes, scikit-learn holds out the same share of both, so other rows than here."""
    for seed in range(4):
        x, y = blobs(seed, 203, 5, 3)
        options = dict(hidden=(12,), learning_rate_init=0.01, batch_size=60, tol=1e-3, n_iter_no_change=4, max_iter=200, one_held_of=10, random_state=seed)
        _, converged = compare("classes", x, y, x[:9], rtol=1e-6, atol=1e-8, **options)
        assert converged
        x, y = curve(seed, 203, 5)
        compare("numbers", x, y, x[:9], rtol=1e-6, atol=1e-8, **options)
    mine, other = [], []
    for seed in range(6):
        x, y = blobs(seed, 300, 5, 2)
        options = dict(hidden=(12,), learning_rate_init=0.01, one_held_of=5, random_state=seed)
        line = parts(run([request("classes", x, y, x, **options)])[0])
        scores = floats(line[2]) * 60
        np.testing.assert_allclose(scores, np.round(scores), atol=1e-9)
        mine.append(np.mean(np.array(line[4].split(), dtype=int) == y))
        other.append(theirs("classes", x, y, **options).score(x, y))
    assert np.mean(mine) > np.mean(other) - 0.02


def test_weighted_rows():
    rng = np.random.default_rng(11)
    for classes in (2, 3):
        x, y = blobs(12, 170, 4, classes)
        weights = rng.uniform(0.1, 3, size=170)
        weights[rng.integers(0, 170, size=20)] = 0
        compare("classes", x, y, x[:9], hidden=(9,), batch_size=50, max_iter=7, weights=weights)
        compare("classes", x, y, x[:9], hidden=(9,), batch_size=50, max_iter=7, weights=np.ones(170))
    x, y = curve(13, 170, 4)
    compare("numbers", x, y, x[:9], hidden=(9,), batch_size=50, max_iter=7, weights=weights)
    x, y = blobs(14, 170, 4, 3)
    compare("classes", x, y, x[:9], hidden=(9,), batch_size=50, max_iter=7, weights=weights, one_held_of=10)


def test_weight_one_changes_nothing():
    x, y = blobs(15, 90, 4, 3)
    plain, weighted = run([request("classes", x, y, x, hidden=(9,), max_iter=5, weights=weights) for weights in ((), np.ones(90))])
    assert plain == weighted


def test_a_batch_without_weight_is_skipped():
    x, y = blobs(16, 40, 4, 3)
    weights = np.where(np.arange(40) < 20, 0.0, 1.0)
    all_rows, some_rows = run([
        request("classes", x, y, x, hidden=(9,), max_iter=5, batch_size=20, shuffle=False, weights=weights),
        request("classes", x[20:], y[20:], x, hidden=(9,), max_iter=5, batch_size=20, shuffle=False, classes=3),
    ])
    assert parts(all_rows)[3:] == parts(some_rows)[3:]


def test_several_numbers():
    x, y = curve(17, 160, 4)
    y = np.stack([y, x[:, 1] ** 2, -y + x[:, 2]], axis=1)
    compare("many", x, y, x[:9], hidden=(10,), max_iter=20, batch_size=50)
    compare("many", x, y, x[:9], hidden=(10,), max_iter=20, batch_size=50, one_held_of=8)


# ---- Slopes

def forward(act, output, layers, x):
    bend = {"identity": lambda s: s, "logistic": lambda s: 1 / (1 + np.exp(-s)), "tanh": np.tanh, "relu": lambda s: np.maximum(0, s)}[act]
    for place, (weights, bases) in enumerate(layers):
        x = x @ weights.T + bases
        if place + 1 < len(layers):
            x = bend(x)
    if output == 0:
        return x
    if output == 1:
        return 1 / (1 + np.exp(-x))
    exps = np.exp(x - x.max(axis=1, keepdims=True))
    return exps / exps.sum(axis=1, keepdims=True)


def loss_of(act, output, layers, x, goals, shares, alpha):
    found = forward(act, output, layers, x)
    if output == 0:
        own = 0.5 * (found - goals) ** 2
    else:
        own = -goals * np.log(found) - ((1 - goals) * np.log(1 - found) if output == 1 else 0)
    return shares @ own.sum(axis=1), (shares @ own.sum(axis=1) + 0.5 * alpha * sum(np.sum(weights**2) for weights, _ in layers)) / shares.sum()


@pytest.mark.parametrize("act", ACTIVATIONS)
@pytest.mark.parametrize("output", [0, 1, 2])
def test_slopes_are_those_of_the_loss(act, output):
    rng = np.random.default_rng(18 + output)
    outs = {0: 2, 1: 1, 2: 3}[output]
    sizes = [4, 5, 6, outs]
    layers = [(rng.normal(size=(after, before)) / 3, rng.normal(size=after) / 3) for before, after in zip(sizes, sizes[1:])]
    x, shares, alpha = rng.normal(size=(11, 4)), rng.uniform(0.2, 2, size=11), 0.7
    goals = {0: rng.normal(size=(11, 2)), 1: rng.integers(0, 2, size=(11, 1)) * 1.0, 2: np.eye(3)[rng.integers(0, 3, size=11)]}[output]
    shown = " ".join(f"{matrix(weights)} {vector(bases)}" for weights, bases in layers)
    line = parts(run([f"net-slopes {ACTIVATIONS.index(act)} {output} {to_word(alpha)} {to_word(shares.sum())} {vector(shares)} {matrix(goals.T)} {matrix(x.T)} "
                      f"{len(layers)} {shown}"])[0])
    own, _ = loss_of(act, output, layers, x, goals, shares, alpha)
    close(floats(line[0]), [own], 1e-12)
    slopes, step = [], 1e-6
    for part in (part for layer in layers for part in layer):
        flat = part.reshape(-1)
        for place in range(len(flat)):
            before, found = flat[place], []
            for side in (step, -step):
                flat[place] = before + side
                found.append(loss_of(act, output, layers, x, goals, shares, alpha)[1])
            flat[place] = before
            slopes.append((found[0] - found[1]) / (2 * step))
    close(floats(line[1]), slopes, 1e-6, 1e-7)


# ---- Odd input

def test_what_gives_no_model():
    x, y = blobs(19, 30, 3, 3)
    number = x[:, 0]
    bad = x.copy()
    bad[4, 1] = math.nan
    huge = x.copy()
    huge[4, 1] = math.inf
    small = dict(hidden=(5,), max_iter=3)
    requests = [
        request("classes", x, y, x, classes=2, **small), request("classes", x, y * 0, x, classes=1, **small), request("classes", x, y[:-1], x, **small),
        request("classes", x, y, x, hidden=(5, 0, 4)), request("classes", bad, y, x, **small), request("classes", huge, y, x, **small),
        request("classes", x[:0], y[:0], x, classes=3, width=3, **small), request("classes", x, y, x, weights=-np.ones(30), **small),
        request("classes", x, y, x, weights=np.ones(29), **small), request("classes", x, y, x, weights=np.zeros(30), **small),
        request("classes", x, y, x, one_held_of=1, **small), request("classes", x, y, x, one_held_of=30, **small),
        request("numbers", x, number[:-1], x, **small), request("numbers", x, np.where(number > 1, math.inf, number), x, **small),
        request("numbers", x, np.where(number > 1, math.nan, number), x, **small), request("many", x, x[:-1], x, **small),
        request("many", x, np.zeros((30, 0)), x, **small),
        request("numbers", x * 1e200, number, x, solver="sgd", **small),
    ]
    assert run(requests) == ["none"] * len(requests)


def test_ragged_rows_and_unseen_classes():
    x, y = blobs(20, 60, 4, 3)
    ragged = [list(row[: 2 + i % 4]) + [9.0] * (i % 3 == 5) for i, row in enumerate(x)]
    full = [row + [0.0] * (4 - len(row)) for row in ragged]
    longer = [row + [7.0] for row in full]
    options = dict(hidden=(6,), max_iter=4, width=4, classes=5)
    one, two, three = run([request("classes", rows, y, rows, **options) for rows in (ragged, full, longer)])
    assert one == two == three
    model = parts(one)
    chances = floats(model[5]).reshape(60, 5)
    close(chances.sum(axis=1), np.ones(60))


def test_no_rounds_and_a_batch_of_nothing():
    x, y = blobs(21, 40, 3, 3)
    none, zero, one = run([
        request("classes", x, y, x, hidden=(4,), max_iter=0), request("classes", x, y, x, hidden=(4,), max_iter=2, batch_size=0),
        request("classes", x, y, x, hidden=(4,), max_iter=2, batch_size=1),
    ])
    assert parts(none)[:3] == ["0", "", ""] and zero == one


def test_threads_change_nothing():
    x, y = blobs(22, 50, 3, 3)
    points = np.random.default_rng(23).normal(size=(9000, 3))
    one, four = run([request("classes", x, y, points, hidden=(4,), max_iter=2, threads=threads) for threads in (1, 4)])
    assert one == four


# ---- Real data

def test_real_data():
    x, y = load_iris(return_X_y=True)
    compare("classes", (x - x.mean(0)) / x.std(0), y, x[:30], hidden=(20,), max_iter=100, rtol=1e-6)
    x, y = load_breast_cancer(return_X_y=True)
    compare("classes", (x - x.mean(0)) / x.std(0), y, x[:30], max_iter=20, rtol=1e-6)
    x, y = load_digits(return_X_y=True)
    model, _ = compare("classes", x / 16, y, x / 16, hidden=(30, 20), max_iter=10, rtol=1e-6, learning_rate_init=0.01)
    assert model.score(x / 16, y) > 0.8
    x, y = load_diabetes(return_X_y=True)
    compare("numbers", x / x.std(0), y, x[:30], max_iter=30, rtol=1e-6, learning_rate_init=0.01)


def study(x, y, points, classes, count=4, **options):
    """Scores on folds of a scaler and a network, the better of two settings, what it says after it was saved, and teams with it."""
    folds = np.random.default_rng(0).permutation(len(x)) % count
    line = run([f"net-study {told(**options)} {classes} {x.shape[1]} {matrix(x)} {counts(folds)} {count} {matrix(points)} " + (counts(y) if classes else vector(y))])[0]
    return parts(line), PredefinedSplit(folds)


@pytest.mark.parametrize("load", [load_iris, load_breast_cancer, load_digits])
def test_networks_in_pipelines_searches_and_teams(load):
    x, y = load(return_X_y=True)
    classes, points = y.max() + 1, x[::7]
    options = dict(hidden=(30,), max_iter=12, learning_rate_init=0.005)
    line, folds = study(x, y, points, classes, **options)
    found, chances = line[3].split()[:len(points)], floats(" ".join(line[3].split()[len(points):]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make = lambda alpha: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(30,), max_iter=12, learning_rate_init=0.005, random_state=0, alpha=alpha))
        scores = [cross_val_score(make(alpha), x, y, cv=folds) for alpha in (1e-4, 100)]
        close(floats(line[0]), scores[0], 1e-12)
        close(floats(line[2]), np.mean(scores, 1), 1e-12)
        assert int(line[1]) == np.argmax(np.mean(scores, 1))
        best = make([1e-4, 100][int(line[1])]).fit(x, y)
        assert [int(one) for one in found] == best.predict(points).tolist()
        close(chances, best.predict_proba(points).ravel(), 1e-6, 1e-9)
        assert line[4] == line[3] and line[5].split()[0] == "1" and line[5].split()[-1] == "0"
        corrected = CalibratedClassifierCV(make(1e-4), method="sigmoid", cv=3).fit(x, y)
        assert np.mean(np.array(line[6].split(), dtype=int) == corrected.predict(points)) > 0.99
        team = VotingClassifier([("network", make(1e-4)), ("bayes", GaussianNB())], voting="soft").fit(x, y)
        assert np.mean(np.array(line[7].split(), dtype=int) == team.predict(points)) > 0.99


def test_numbers_in_pipelines_and_searches():
    x, y = load_diabetes(return_X_y=True)
    line, folds = study(x, y, x[:40], 0, hidden=(20, 10), max_iter=40, learning_rate_init=0.02)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make = lambda alpha: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(20, 10), max_iter=40, learning_rate_init=0.02, random_state=0, alpha=alpha))
        means = [np.mean(cross_val_score(make(alpha), x, y, cv=folds)) for alpha in (1e-4, 10)]
        close(floats(line[1]), means, 1e-6)
        assert int(line[0]) == np.argmax(means)
        close(floats(line[2]), make([1e-4, 10][int(line[0])]).fit(x, y).predict(x[:40]), 1e-6)
    assert line[3] == line[2]


def judged(model, x, goals):
    """The loss with the part for large weights, and the greatest slope, by scikit-learn's own function."""
    activations = [x] + [None] * (len(model.coefs_))
    slopes, bases = [np.empty_like(w) for w in model.coefs_], [np.empty_like(b) for b in model.intercepts_]
    loss, slopes, bases = model._backprop(x, goals, None, activations, [None] * len(model.coefs_), slopes, bases)
    return loss, max(np.abs(part).max() for part in [*slopes, *bases])


def with_weights(model, words):
    """scikit-learn's model with the weights that these words tell."""
    at = 0
    for i, (coefs, bases) in enumerate(zip(model.coefs_, model.intercepts_)):
        size, end = coefs.size, at + coefs.size
        model.coefs_[i] = words[at:end].reshape(coefs.T.shape).T
        model.intercepts_[i] = words[end:end + bases.size]
        at = end + bases.size
    assert at == len(words)
    return model


@pytest.mark.parametrize("kind", ["classes", "two", "numbers"])
def test_whole_batches_find_the_only_low_point_without_hidden_layers(kind):
    """With no hidden layer and with `alpha` there is just one low point, so both must end there."""
    x, y = blobs(3, 200, 4, 2 if kind == "two" else 3)
    y = x @ [1.0, -2, 0.5, 0] + np.sin(y) if kind == "numbers" else y
    options = dict(hidden=(), solver="lbfgs", alpha=1.0, tol=1e-9, max_iter=2000)
    line = parts(run([request("numbers" if kind == "numbers" else "classes", x, y, x, least=0.0, **options)])[0])
    model = theirs("numbers" if kind == "numbers" else "classes", x, y, max_fun=100_000, **options)
    assert line[0] == "1" and len(floats(line[1])) < 60
    ours = with_weights(model, floats(line[3]))
    goals = np.asarray(y, dtype=float).reshape(-1, 1) if kind != "classes" else np.eye(3)[y]
    loss, steepest = judged(ours, x, goals)
    close(floats(line[1])[-1], loss, 1e-12)
    assert steepest < 1e-7
    again = theirs("numbers" if kind == "numbers" else "classes", x, y, max_fun=100_000, **options)
    assert loss <= judged(again, x, goals)[0] * (1 + 1e-12)
    close(all_weights(ours), all_weights(again), 1e-4, 1e-4)


def test_whole_batches_get_about_as_low_as_scikit_learn():
    """There are many low points with hidden layers, and which one a run ends in is chance. So this looks at many runs together."""
    ratios, calls = [], []
    for kind in ["classes", "two", "numbers"]:
        for activation in ACTIVATIONS:
            for seed in range(8):
                x, y = blobs(seed, 150, 5, 2 if kind == "two" else 3)
                y = np.sin(x[:, 0]) * 3 + x[:, 1] ** 2 if kind == "numbers" else y
                options = dict(hidden=(12,), solver="lbfgs", activation=activation, alpha=0.01, max_iter=300, random_state=seed)
                line = parts(run([request("numbers" if kind == "numbers" else "classes", x, y, x, **options)])[0])
                heights = floats(line[1])
                assert (np.diff(heights) <= 0).all() and line[2] == ""
                model = theirs("numbers" if kind == "numbers" else "classes", x, y, **options)
                ratios.append(heights[-1] / model.loss_)
                calls.append(len(heights) / model.n_iter_)
    assert 0.9 < np.median(ratios) < 1.03, np.round(ratios, 2)
    assert np.exp(np.mean(np.log(ratios))) < 1.08, np.round(ratios, 2)
    assert np.mean(calls) < 1.2


def test_whole_batches_of_rows_with_weights_and_none():
    x, y = blobs(5, 60, 3, 2)
    weights = np.random.default_rng(1).integers(0, 3, 60).astype(float)
    options = dict(hidden=(4,), solver="lbfgs", activation="tanh", max_iter=25)
    twice = np.repeat(np.arange(60), weights.astype(int))
    one, other = run([request("classes", x, y, x[:5], weights=weights, **options), request("classes", x[twice], y[twice], x[:5], **options)])
    close(floats(parts(one)[1])[:15], floats(parts(other)[1])[:15], 1e-7)
    lines = run([request("classes", x, y, x[:5], max_iter=0, solver="lbfgs", hidden=(4,)), request("classes", x, y, x[:5], max_iter=0, hidden=(4,)),
                 request("classes", x, y, x[:5], weights=np.zeros(60), solver="lbfgs", hidden=(4,)),
                 request("classes", np.full((60, 3), math.nan), y, x[:5], solver="lbfgs", hidden=(4,)),
                 request("classes", x, y, x[:5], memory=0, **options), request("classes", x, y, x[:5], one_held_of=3, **options),
                 request("classes", x, y, x[:5], **options)])
    assert lines[2] == lines[3] == "none"
    first = [parts(line) for line in lines]
    assert first[0][3:] == first[1][3:] and first[0][0] == "0"
    straight = floats(first[4][1])
    assert (np.diff(straight) <= 0).all() and straight[-1] >= floats(first[6][1])[-1]
    assert first[5] == first[6]


def test_many_rows_at_once():
    """Rows go through in blocks of 256, so this has whole blocks, a part of one, and enough of them for threads."""
    x, y = blobs(2, 4300, 4, 3)
    options = dict(hidden=(6,), solver="lbfgs", activation="tanh", max_iter=6, alpha=0.5)
    lines = run([request("classes", x, y, x[:9], threads=threads, **options) for threads in (1, 2, 5)])
    assert lines[0] == lines[1] == lines[2]
    line = parts(lines[0])
    ours = with_weights(theirs("classes", x, y, **options), floats(line[3]))
    close(floats(line[1])[-1], judged(ours, x, np.eye(3)[y])[0], 1e-12)
    few = parts(run([request("classes", x[:512], y[:512], x[:9], **options)])[0])
    ours = with_weights(ours, floats(few[3]))
    close(floats(few[1])[-1], judged(ours, x[:512], np.eye(3)[y[:512]])[0], 1e-12)
