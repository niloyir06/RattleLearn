"""The whole of `KMeans`: its first centers, several starts and weights. `test_cluster.py` has the rounds from given centers."""

import warnings

import numpy as np
import pytest
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.datasets import load_digits, load_iris, load_wine, make_blobs
from sklearn.metrics import adjusted_rand_score

from harness import close, matrix, of_word, plain_distance, plain_sum, ragged, run, same_bits, to_word, vector, wild
from lloyd import one_round, rounds_of


def request(x, clusters, tries, seed, starts=1, threads=1, rounds=300, weights=None, width=None, tol=0.0):
    width = np.shape(x)[1] if width is None else width
    name, last = ("random_kmeans", "") if weights is None else ("random_kmeans-weighted", " " + vector(weights))
    return f"{name} {clusters} {rounds} {to_word(tol)} {tries} {starts} {seed} {threads} {width} {matrix(x)}{last}"


def read(line, x, clusters):
    words = line.split()
    cells = clusters * x.shape[1]
    labels = np.array(words[cells:], dtype=int)
    assert len(labels) == len(x)
    return np.array([of_word(word) for word in words[:cells]]).reshape(clusters, -1), labels


def inertia(centers, x, weights=1.0):
    return (((x[:, None] - centers) ** 2).sum(2).min(1) * weights).sum()


def blobs(rng, height=None, width=None, clusters=None):
    clusters = clusters or int(rng.integers(2, 7))
    height, width = height or int(rng.integers(40, 200)), width or int(rng.integers(1, 6))
    return clusters, rng.normal(size=(clusters, width))[rng.integers(0, clusters, height)] * 4 + rng.normal(size=(height, width))


def some_weights(rng, height, kind):
    return [rng.random(height) * 10, rng.integers(0, 4, height).astype(float) + (np.arange(height) == 0), 10.0 ** rng.integers(-3, 4, height)][kind % 3]


# ---- The first centers

def pick(shares, random):
    limit = random.random_sample() * plain_sum(shares)
    total, place = 0.0, 0
    for place, share in enumerate(shares):
        total += share
        if limit < total:
            break
    return place


def spread_by_definition(rows, weights, clusters, tries, random):
    """What `spread` in `seeding/specs/Lib.antt` says, step by step."""
    gaps_from = lambda place: [weight * plain_distance(row, rows[place]) for row, weight in zip(rows, weights)]
    chosen = [pick(weights, random)]
    near = gaps_from(chosen[0])
    for _ in range(clusters - 1):
        best = None
        for _ in range(max(tries, 1)):
            place = pick(near, random)
            gaps = [gap if gap < old else old for gap, old in zip(gaps_from(place), near)]
            if best is None or plain_sum(gaps) < best[0]:
                best = plain_sum(gaps), gaps, place
        near = best[1]
        chosen.append(best[2])
    return [rows[place] for place in chosen]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("tries", range(1, 10))
def test_starts_by_their_definition_to_the_bit(tries, weighted):
    """For each number of tries, since four at a time go another way than what is left over. The same goes for the rows."""
    rng = np.random.default_rng(tries)
    cases = []
    for height in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 16, 30]:
        for kind in range(3):
            width = int(rng.integers(1, 11))
            rows = rng.normal(size=(height, width)).tolist()
            if kind == 1:
                rows = rng.integers(0, 2, size=(height, width)).astype(float).tolist()
            if kind == 2:
                rows = ragged(rng, wild(rng, height, width), width)
            weights = some_weights(rng, height, int(rng.integers(0, 3))) if weighted else np.ones(height)
            cases.append((rows, width, weights, int(rng.integers(1, 8)), int(rng.integers(0, 2**32)), int(rng.choice([1, 3]))))
    requests = [request(rows, clusters, tries, seed, threads=threads, rounds=0, weights=weights if weighted else None, width=width)
                for rows, width, weights, clusters, seed, threads in cases]
    for (rows, width, weights, clusters, seed, _), line in zip(cases, run(requests)):
        with np.errstate(all="ignore"):
            expected = [value for center in spread_by_definition(rows, weights.tolist(), clusters, tries, np.random.RandomState(seed)) for value in center]
        same_bits([of_word(word) for word in line.split()[: len(expected)]], expected)


@pytest.mark.parametrize("weighted", [False, True])
def test_starts_are_those_of_kmeans_plusplus(weighted):
    rng = np.random.default_rng(50)
    cases = []
    for seed in range(120):
        clusters, x = blobs(rng)
        cases.append((x, clusters, int(rng.integers(1, 7)), seed, some_weights(rng, len(x), seed) if weighted else None))
    requests = [request(x, clusters, tries, seed, rounds=0, weights=weights) for x, clusters, tries, seed, weights in cases]
    for (x, clusters, tries, seed, weights), line in zip(cases, run(requests)):
        theirs, _ = kmeans_plusplus(x, clusters, sample_weight=weights, n_local_trials=tries, random_state=seed)
        same_bits(read(line, x, clusters)[0].ravel(), theirs.ravel())


@pytest.mark.parametrize("weighted", [False, True])
def test_random_samples_are_those_of_choice(weighted):
    """Also if many are drawn twice, so that it takes several rounds of draws."""
    rng = np.random.default_rng(51)
    cases = []
    for seed in range(150):
        height = int(rng.integers(1, 40))
        x = rng.normal(size=(height, 2))
        weights = some_weights(rng, height, seed) if weighted else np.ones(height)
        cases.append((x, weights, int(rng.integers(1, (weights > 0).sum() + 1)), seed))
    requests = [request(x, clusters, 0, seed, rounds=0, weights=weights if weighted else None) for x, weights, clusters, seed in cases]
    for (x, weights, clusters, seed), line in zip(cases, run(requests)):
        places = np.random.RandomState(seed).choice(len(x), size=clusters, replace=False, p=weights / weights.sum())
        same_bits(read(line, x, clusters)[0].ravel(), x[places].ravel())


def test_fewer_rows_than_clusters():
    x = np.array([[0.0, 1.0], [5.0, 6.0], [7.0, 7.0]])
    all_rows, some = run([request(x, 5, 0, 1, rounds=3), request(x, 5, 0, 1, rounds=3, weights=[1.0, 0.0, 2.0])])
    centers, labels = read(all_rows, x, 3)
    assert sorted(centers.tolist()) == x.tolist() and sorted(labels) == [0, 1, 2]
    # A row that weighs nothing is no first center, but it gets a label.
    assert sorted(read(some, x, 2)[0].tolist()) == [[0.0, 1.0], [7.0, 7.0]]
    assert run([request(np.zeros((0, 2)), 3, tries, 1, starts=4, width=2) for tries in (0, 2)]) == ["", ""]


def test_more_clusters_than_places():
    x = np.repeat([[1.0, 2.0], [3.0, 4.0]], 5, axis=0)
    for tries in (0, 2):
        assert inertia(read(run([request(x, 4, tries, 0, starts=3)])[0], x, 4)[0], x) == 0


# ---- Whole fits

def scikit(x, clusters, tries, seed, starts, weights=None, rounds=300, tol=0):
    """scikit-learn's own number of tries is 2 plus the logarithm of the clusters."""
    model = KMeans(clusters, init="k-means++" if tries else "random", n_init=starts, random_state=seed, tol=tol, max_iter=rounds, algorithm="lloyd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(x, sample_weight=weights)


def matched(ours, theirs):
    """How the first centers are numbered in the second."""
    order = ((ours[:, None] - theirs) ** 2).sum(2).argmin(1)
    assert sorted(order) == list(range(len(ours)))
    return order


def compare(line, x, clusters, theirs, weights=None):
    centers, labels = read(line, x, clusters)
    order = matched(centers, theirs.cluster_centers_)
    close(centers, theirs.cluster_centers_[order], rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(order[labels], theirs.labels_)
    close(inertia(centers, x, 1.0 if weights is None else weights), theirs.inertia_, rtol=1e-9)
    return (order == np.arange(clusters)).all()


@pytest.mark.parametrize("kind", ["k-means++", "random"])
@pytest.mark.parametrize("weighted", [False, True])
def test_fits_with_several_starts_are_those_of_scikit_learn(kind, weighted):
    """The same seed gives the same clusters, since the same random numbers are used in the same way through all starts.

    With a tolerance, two runs may end with the same clusters and slightly other centers. scikit-learn then keeps the first of
    them, and the library the one with the less inertia."""
    rng = np.random.default_rng(52)
    cases = []
    for seed in range(60):
        clusters, x = blobs(rng)
        weights = rng.random(len(x)) + 0.1 if weighted else None
        x = x * 10.0 ** rng.integers(-3, 4)
        cases.append((x, clusters, 2 + int(np.log(clusters)) if kind == "k-means++" else 0, seed, int(rng.choice([1, 2, 5, 10])), weights, [0, 1e-4, 0.03][seed % 3]))
    requests = [request(x, clusters, tries, seed, starts, 1 + seed // 3 % 3, weights=weights, tol=tol) for x, clusters, tries, seed, starts, weights, tol in cases]
    same_order = 0
    for (x, clusters, tries, seed, starts, weights, tol), line in zip(cases, run(requests)):
        theirs = scikit(x, clusters, tries, seed, starts, weights, tol=tol)
        if tol and starts > 1:
            centers, labels = read(line, x, clusters)
            assert adjusted_rand_score(theirs.labels_, labels) == 1
            assert inertia(centers, x, 1.0 if weights is None else weights) <= theirs.inertia_ * (1 + 1e-9)
            same_order += 1
        else:
            same_order += compare(line, x, clusters, theirs, weights)
    # Runs that reach the same clusters differ by rounding errors, so another of them may be the best by a hair.
    assert same_order >= 45


@pytest.mark.parametrize("load, clusters", [(load_iris, 3), (load_wine, 3), (load_digits, 10)])
def test_real_data(load, clusters):
    x = load().data
    tries = 2 + int(np.log(clusters))
    weights = np.random.default_rng(1).random(len(x)) + 0.5
    plain, weighed = run([request(x, clusters, tries, 0, 10), request(x, clusters, tries, 0, 10, weights=weights)])
    compare(plain, x, clusters, scikit(x, clusters, tries, 0, 10))
    compare(weighed, x, clusters, scikit(x, clusters, tries, 0, 10, weights), weights)


def test_the_tolerance_is_a_share_of_the_variance():
    """How many rounds a tolerance leaves out, for wide and narrow columns, columns without a spread, and weights, which don't
    change the variances."""
    rng = np.random.default_rng(50)
    fewer = 0
    for case in range(40):
        clusters, x = blobs(rng, 300, 3, 6)
        x = x * [1.0, 100.0, 0.0 if case % 4 == 0 else 1.0]
        weights = rng.random(300) * 5 if case % 2 else None
        long, short = run([request(x, clusters, 3, case, weights=weights, tol=tol) for tol in (0.0, 1e-2)])
        compare(short, x, clusters, scikit(x, clusters, 3, case, 1, weights, tol=1e-2), weights)
        fewer += long != short
        first = np.array(spread_by_definition(x.tolist(), (np.ones(300) if weights is None else weights).tolist(), clusters, 3, np.random.RandomState(case)))
        centers = rounds_of(x, first, 300, weights, 1e-2 * np.mean(np.var(x, axis=0)))
        same_bits(read(short, x, clusters)[0].ravel(), np.ravel(centers))
        assert run([request(x, clusters, 3, case, weights=weights, tol=tol) for tol in (-1.0, np.nan)]) == [long, long]
    assert fewer > 20


def test_a_few_rounds_each():
    rng = np.random.default_rng(53)
    x = rng.normal(size=(300, 3))
    lines = run([request(x, 6, 3, 9, 4, rounds=rounds) for rounds in (1, 2, 5)])
    for rounds, line in zip((1, 2, 5), lines):
        compare(line, x, 6, scikit(x, 6, 3, 9, 4, rounds=rounds))


@pytest.mark.parametrize("weighted", [False, True])
def test_the_first_of_the_best_runs_is_kept(weighted):
    """Each run by itself, from first centers that are chosen here with the random numbers that the runs before it left."""
    kept = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x = blobs(rng, 60, 2, 8)[1]
        weights = some_weights(rng, 60, 2) if weighted else None
        random = np.random.RandomState(seed)
        firsts = [spread_by_definition(x.tolist(), (weights if weighted else np.ones(60)).tolist(), 8, 1, random) for _ in range(6)]
        runs = [line.split() for line in run([rounds_request(x, np.array(first), 300, weights) for first in firsts])]
        values = [of_word(words[0]) for words in runs]
        for starts, line in enumerate(run([request(x, 8, 1, seed, starts, weights=weights) for starts in range(7)])):
            best = int(np.argmin(values[: max(starts, 1)]))
            assert line.split() == runs[best][1:]
        kept.append(best)
    assert len(set(kept)) > 3


def test_several_starts_find_clusters_that_one_misses():
    x, truth = make_blobs(600, 2, centers=12, cluster_std=0.4, center_box=(-30, 30), random_state=5)
    right = {}
    for starts in (1, 30):
        lines = run([request(x, 12, 1, seed, starts) for seed in range(10)])
        right[starts] = sum(adjusted_rand_score(truth, read(line, x, 12)[1]) == 1 for line in lines)
    assert right[1] < 8 and right[30] == 10


def test_a_run_ends_once_it_settles():
    """This many rounds would take years."""
    clusters, x = blobs(np.random.default_rng(54), 500, 3, 4)
    weights = np.arange(500) % 5 + 1.0
    for some in (None, weights):
        usual, long = run([request(x, clusters, 3, 1, 3, rounds=rounds, weights=some) for rounds in (300, 10**15)])
        assert usual == long


# ---- Weights

def rounds_request(x, start, rounds, weights, threads=1, limit=0.0):
    name, last = ("kmeans", "") if weights is None else ("kmeans-weighted", " " + vector(weights))
    return f"{name} {threads} {x.shape[1]} {rounds} {to_word(limit)} {matrix(start)} {matrix(x)}{last}"


def test_weighted_rounds_from_given_centers():
    rng = np.random.default_rng(55)
    cases = []
    for case in range(60):
        clusters, x = blobs(rng)
        weights = rng.random(len(x)) + 0.05
        cases.append((x, x[rng.choice(len(x), clusters, replace=False)], weights))
    for (x, start, weights), line in zip(cases, run([rounds_request(x, start, 200, weights) for x, start, weights in cases])):
        theirs = KMeans(len(start), init=start, n_init=1, tol=0, max_iter=200, algorithm="lloyd").fit(x, sample_weight=weights)
        words = line.split()
        close(of_word(words[0]), theirs.inertia_)
        close(np.array([of_word(word) for word in words[1 : 1 + start.size]]).reshape(start.shape), theirs.cluster_centers_, atol=1e-10)
        np.testing.assert_array_equal(np.array(words[1 + start.size :], dtype=int), theirs.labels_)


def test_weighted_rounds_by_their_definition_to_the_bit():
    rng = np.random.default_rng(56)
    cases = []
    for height in [1, 2, 3, 5, 63, 64, 65, 200, 1023, 1024, 1025, 2500]:
        for kind in range(3):
            width, clusters = int(rng.integers(1, 10)), int(rng.integers(1, 11))
            x = rng.normal(size=(height, width))
            # The last center is so far away that it gets no row at first.
            start = np.vstack([rng.normal(size=(clusters, width)), np.full((1, width), 1e6)])
            cases.append((x, start, some_weights(rng, height, kind), int(rng.integers(1, 4)), int(rng.integers(1, 6))))
    lines, bare = run([rounds_request(x, start, rounds, weights, threads) for x, start, weights, rounds, threads in cases]), 0
    for (x, start, weights, rounds, _), line in zip(cases, lines):
        centers = start.tolist()
        for _ in range(rounds):
            centers, count = one_round(x, centers, weights)
            bare += count > 1
        words = line.split()
        same_bits([of_word(word) for word in words[1 : 1 + start.size]], np.ravel(centers))
        gaps = [weight * plain_distance(row, centers[int(label)]) for row, weight, label in zip(x, weights, words[1 + start.size :])]
        same_bits([of_word(words[0])], [plain_sum(gaps)])
    assert bare > 10


def test_rows_without_weight_are_like_none():
    """Not even if one of them is the farthest from its center."""
    rng = np.random.default_rng(51)
    for case in range(30):
        clusters, x = blobs(rng)
        weights = rng.random(len(x)) * (rng.random(len(x)) < 0.7)
        x[np.flatnonzero(weights == 0)[0]] += 500.0
        start = np.vstack([x[weights > 0][:clusters], np.full((1 + case % 2, x.shape[1]), 1e6)])
        for rounds in (1, 100):
            all_rows, some = run([rounds_request(x, start, rounds, weights), rounds_request(x[weights > 0], start, rounds, weights[weights > 0])])
            numbers = lambda line: [of_word(word) for word in line.split()[: 1 + start.size]]
            close(numbers(all_rows), numbers(some), rtol=1e-12, atol=1e-12)
            theirs = KMeans(len(start), init=start, n_init=1, tol=0, max_iter=rounds, algorithm="lloyd")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                theirs.fit(x[weights > 0], sample_weight=weights[weights > 0])
            close(numbers(some)[0], theirs.inertia_, rtol=1e-9)


def test_equal_weights_are_like_none():
    rng = np.random.default_rng(57)
    for seed in range(20):
        clusters, x = blobs(rng, height=int(rng.choice([50, 1500])))
        plain, ones, eights = run([request(x, clusters, seed % 4, seed, 3, weights=weights) for weights in (None, np.ones(len(x)), np.full(len(x), 8.0))])
        assert plain == ones == eights


def test_a_weight_of_3_is_like_3_rows():
    rng = np.random.default_rng(58)
    for _ in range(30):
        clusters, x = blobs(rng)
        weights = rng.integers(0, 4, len(x))
        start = x[weights > 0][:clusters]
        weighed, repeated = run([rounds_request(x, start, 100, weights.astype(float)), rounds_request(np.repeat(x, weights, axis=0), start, 100, None)])
        ours, theirs = weighed.split(), repeated.split()
        numbers = lambda words: [of_word(word) for word in words[: 1 + start.size]]
        close(numbers(ours), numbers(theirs), rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(np.repeat(ours[1 + start.size :], weights), theirs[1 + start.size :])


def test_unusable_weights():
    x = np.random.default_rng(59).normal(size=(6, 2))
    bad = [[], [1.0] * 5, [1.0] * 7, [0.0] * 6, [1, 1, -1, 1, 1, 1], [1, np.nan, 1, 1, 1, 1], [1, np.inf, 1, 1, 1, 1], [1e308] * 6]
    assert run([request(x, 2, tries, 1, 2, weights=weights) for weights in bad for tries in (0, 2)]) == ["none"] * 16


def test_threads_change_no_bit():
    rng = np.random.default_rng(60)
    clusters, x = blobs(rng, 60_000, 3, 5)
    for weights in (None, rng.random(len(x))):
        for tries in (0, 3):
            lines = run([request(x, clusters, tries, 7, 2, threads=threads, rounds=20, weights=weights) for threads in (0, 1, 2, 4, 9)])
            assert len(set(lines)) == 1


def test_wild_tables_survive():
    rng = np.random.default_rng(61)
    requests = []
    for seed in range(200):
        height, width = int(rng.integers(0, 12)), int(rng.integers(0, 6))
        rows = ragged(rng, wild(rng, height, width), width)
        weights = some_weights(rng, height, seed) if height and seed % 2 else None
        requests.append(request(rows, int(rng.integers(0, 6)), seed % 4, seed, seed % 5, threads=1 + seed % 3, rounds=5, weights=weights, width=width))
    assert len(run(requests)) == len(requests)
