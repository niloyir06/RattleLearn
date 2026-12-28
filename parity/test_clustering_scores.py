"""Scores of clusterings, against scikit-learn and against their definitions."""

import math

import numpy as np
import pytest
from sklearn import datasets, metrics
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.preprocessing import StandardScaler

from harness import cells, close, counts, floats, matrix, plain_distance, plain_sum, ragged, run, same_bits, to_word, wild

NAMES = ["both", "first", "second", "neither", "rand", "adjusted_rand", "fowlkes_mallows", "entropy", "mutual_info",
         "normalized_mutual_info", "homogeneity", "completeness", "v_measure"]


def agreement(truth, guess, beta=1.0):
    return f"agreement {counts(truth)} {counts(guess)} {to_word(beta)}"


def separation(rows, labels, threads=1):
    return f"separation {threads} {matrix(rows)} {counts(labels)}"


def read(line):
    """The three scores and the silhouettes, or `None` for each."""
    words = line.split()
    scores = [None if word == "-" else floats(word)[0] for word in words[:3]]
    return scores, None if words[3:] == ["-"] else floats(" ".join(words[3:]))


def their_agreement(truth, guess, beta=1.0):
    table = metrics.cluster.pair_confusion_matrix(truth, guess)
    sizes = np.unique(truth, return_counts=True)[1]
    return [
        table[1, 1], table[1, 0], table[0, 1], table[0, 0],
        metrics.rand_score(truth, guess), metrics.adjusted_rand_score(truth, guess), metrics.fowlkes_mallows_score(truth, guess),
        float(-np.sum(sizes / len(truth) * np.log(sizes / len(truth)))), metrics.mutual_info_score(truth, guess),
        metrics.normalized_mutual_info_score(truth, guess), metrics.homogeneity_score(truth, guess),
        metrics.completeness_score(truth, guess), metrics.v_measure_score(truth, guess, beta=beta),
    ]


def check_agreement(cases):
    lines = run([agreement(*case) for case in cases])
    for case, line in zip(cases, lines):
        ours, theirs = floats(line), their_agreement(*case)
        assert list(ours[:4]) == list(theirs[:4])  # Whole numbers, so there is nothing to round.
        close(ours[4:], theirs[4:], rtol=1e-11, atol=1e-12)


def check_separation(cases, threads=1):
    lines = run([separation(rows, labels, threads) for rows, labels in cases])
    for (rows, labels), line in zip(cases, lines):
        scores, samples = read(line)
        close(scores, [metrics.silhouette_score(rows, labels), metrics.calinski_harabasz_score(rows, labels),
                       metrics.davies_bouldin_score(rows, labels)], rtol=1e-9)
        # Where rows are close to each other, scikit-learn's distances are off by up to about 1e-8.
        close(samples, metrics.silhouette_samples(rows, labels), rtol=1e-7, atol=1e-7)


def their_kinds(first, second):
    size = min(len(first), len(second))
    pairs = sorted(zip(first[:size], second[:size]))
    lengths = [pairs.count(pair) for pair in dict.fromkeys(pairs)]
    known = sorted(set(first))
    return [[first.count(kind) for kind in known], [known.index(label) for label in first], lengths, first]


def test_kinds():
    """Python's own lists as the reference, with labels up to the greatest 64-bit number."""
    rng = np.random.default_rng(900)
    top = 2**64 - 1
    cases = [([], []), ([5], []), ([], [5]), ([top], [top]), ([0, top, 0, top - 1], [top, 0, top, 0, 3])]
    for case in range(200):
        labels = [0, 1, 2, 3, 2**32, 2**32 + 1, 2**63, top] if case % 2 else list(range(int(rng.integers(1, 40))))
        cases.append(tuple([labels[i] for i in rng.integers(0, len(labels), int(rng.integers(0, 60)))] for _ in range(2)))
    for (first, second), line in zip(cases, run([f"kinds {counts(a)} {counts(b)}" for a, b in cases])):
        words, lists = [int(word) for word in line.split()], []
        while words:
            lists.append(words[1 : 1 + words[0]])
            words = words[1 + words[0] :]
        assert lists == their_kinds(first, second)


def test_agreement_on_random_groups():
    """Unrelated groups, groups that mostly agree, many small ones and few large ones."""
    rng = np.random.default_rng(901)
    cases = []
    for case in range(200):
        size = int(rng.choice([1, 2, 3, 10, 100, 1000]))
        truth = rng.integers(0, int(rng.choice([1, 2, 5, 50, 2000])), size)
        guess = rng.integers(0, int(rng.choice([1, 2, 5, 50, 2000])), size)
        if case % 2:
            guess = np.where(rng.random(size) < 0.8, (truth * 7 + 3) % 2003, guess)
        cases.append((truth, guess, float(rng.choice([0.1, 0.5, 1.0, 2.0]))))
    check_agreement(cases)


def test_agreement_at_its_ends():
    same, each, halves = [4] * 6, list(range(6)), [0, 0, 0, 1, 1, 1]
    check_agreement([(a, b) for a in (same, each, halves, [0, 1] * 3) for b in (same, each, halves, [0, 1] * 3)])
    # Without rows, or with one, there are no pairs.
    empty = np.array([], dtype=int)
    none, one = (list(floats(line)) for line in run([agreement(empty, empty), agreement([3], [9])]))
    assert none == one == [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1]
    check_agreement([([3], [9])])
    for name in ("rand", "adjusted_rand", "fowlkes_mallows", "normalized_mutual_info", "homogeneity", "completeness", "v_measure"):
        assert none[NAMES.index(name)] == getattr(metrics, f"{name}_score")(empty, empty)
    with pytest.raises(ValueError):  # scikit-learn has no mutual information of nothing. Ours is 0.
        metrics.mutual_info_score(empty, empty)


def test_agreement_does_not_depend_on_numbers_or_the_longer_list():
    rng = np.random.default_rng(902)
    truth, guess = rng.integers(0, 6, 500), rng.integers(0, 9, 500)
    names = rng.permutation([0, 1, 17, 2**32, 2**32 + 1, 2**40, 2**62, 2**63 - 1, 5])
    plain, renamed, longer, turned = (
        floats(line) for line in run([
            agreement(truth, guess), agreement(names[truth], names[guess]), agreement(truth, [*guess, 1, 2, 3]), agreement(guess, truth)])
    )
    assert list(plain[:7]) == list(renamed[:7])  # These only add up whole numbers.
    close(renamed, plain, rtol=1e-13)
    same_bits(longer, plain)
    close(turned[[0, 2, 1, 3, 4, 5, 6, 8, 9, 11, 10, 12]], plain[[0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12]], rtol=1e-12)


def test_agreement_on_many_rows():
    """The squares of the sizes are far beyond 32 bits here."""
    rng = np.random.default_rng(903)
    truth = rng.integers(0, 4, 200_000)
    check_agreement([(truth, np.where(rng.random(200_000) < 0.7, truth, rng.integers(0, 30, 200_000)))])


def test_chance_gives_no_adjusted_rand_index():
    rng = np.random.default_rng(904)
    lines = run([agreement(rng.integers(0, 10, 2000), rng.integers(0, 10, 2000)) for _ in range(60)])
    adjusted = np.array([floats(line)[NAMES.index("adjusted_rand")] for line in lines])
    assert abs(adjusted.mean()) < 5e-4 and (adjusted < 0).any() and (adjusted > 0).any()


def silhouettes_by_definition(rows, labels):
    known = sorted(set(labels))
    out = []
    for i, row in enumerate(rows):
        sums = {kind: 0.0 for kind in known}
        for other, label in zip(rows, labels):
            root = plain_distance(row, other)
            sums[label] += math.sqrt(root) if not math.isnan(root) else math.nan
        own = labels[i]
        size = labels.count(own)
        if size == 1:
            out.append(0.0)
            continue
        near, far = np.float64(sums[own]) / (size - 1), np.float64(math.inf)
        for kind in known:
            mean = np.float64(math.inf) if kind == own else np.float64(sums[kind]) / labels.count(kind)
            far = np.fmin(mean, far)
        most = far if near < far else near
        out.append(0.0 if most == 0.0 else (far - near) / most)
    return out


def by_centers(rows, labels):
    """Calinski and Harabasz's score, and Davies and Bouldin's."""
    width, known = len(rows[0]), sorted(set(labels))
    members = {kind: [i for i, label in enumerate(labels) if label == kind] for kind in known}
    centers = [[np.float64(plain_sum(cells([rows[i] for i in members[kind]], j))) / len(members[kind]) for j in range(width)] for kind in known]
    middle = [np.float64(plain_sum(cells(rows, j))) / len(rows) for j in range(width)]
    gaps = [np.float64(plain_distance(row, centers[known.index(label)])) for row, label in zip(rows, labels)]
    inside = plain_sum(gaps)
    apart = plain_sum(np.float64(len(members[kind])) * plain_distance(center, middle) for kind, center in zip(known, centers))
    first = 1.0 if inside == 0 else apart * np.float64(len(rows) - len(known)) / (inside * np.float64(len(known) - 1))
    spreads = [np.float64(plain_sum(np.sqrt(gaps[i]) for i in members[kind])) / len(members[kind]) for kind in known]
    worst = []
    for i in range(len(known)):
        most = np.float64(-math.inf)
        for j in range(len(known)):
            far = np.sqrt(np.float64(plain_distance(centers[i], centers[j])))
            most = np.fmax(0.0 if i == j or far == 0 else (spreads[i] + spreads[j]) / far, most)
        worst.append(most)
    return first, np.float64(plain_sum(worst)) / len(known)


def test_separation_is_its_definition():
    """Bit for bit, also with rows of different lengths, infinities and NaNs, and with several threads."""
    rng = np.random.default_rng(905)
    cases = []
    for case in range(200):
        height, width = int(rng.integers(3, 30)), int(rng.integers(1, 12))
        rows = wild(rng, height, width) if case % 2 else rng.normal(size=(height, width))
        rows = ragged(rng, rows, width) if case % 4 > 1 else [list(row) for row in rows]
        kinds = int(rng.integers(2, height))
        labels = [*range(kinds), *rng.integers(0, kinds, height - kinds)]
        names = rng.choice(1000, kinds, replace=False)
        if len(rows[0]):
            cases.append((rows, [int(names[label]) for label in rng.permutation(labels)]))
    lines = run([separation(rows, labels, 1 + case % 3) for case, (rows, labels) in enumerate(cases)])
    with np.errstate(all="ignore"):
        for (rows, labels), line in zip(cases, lines):
            scores, samples = read(line)
            expected = silhouettes_by_definition(rows, labels)
            same_bits(samples, expected)
            same_bits(scores, [np.float64(plain_sum(expected)) / len(rows), *by_centers(rows, labels)])


def test_separation_on_random_clusters():
    rng = np.random.default_rng(906)
    cases = []
    for case in range(60):
        height, width, kinds = int(rng.integers(20, 400)), int(rng.choice([1, 2, 3, 8, 9, 40])), int(rng.integers(2, 12))
        labels = [*range(kinds), *rng.integers(0, kinds, height - kinds)]
        rows = rng.normal(size=(height, width)) * 10.0 ** rng.integers(-2, 4) + rng.normal(size=(kinds, width))[labels] * rng.choice([0, 1, 5])
        cases.append((rows, np.array(labels)))
    check_separation(cases)


@pytest.mark.parametrize("name", ["iris", "wine", "breast_cancer", "digits"])
def test_choosing_between_clusterings(name):
    """What one does with these scores: cluster real data in several ways, and compare."""
    data = getattr(datasets, f"load_{name}")()
    rows = StandardScaler().fit_transform(data.data)
    found = [KMeans(k, n_init=2, random_state=0).fit_predict(rows) for k in range(2, 8)]
    found += [AgglomerativeClustering(k, linkage=linkage).fit_predict(rows) for k in (2, 3) for linkage in ("ward", "single")]
    check_separation([(rows, labels) for labels in found], threads=4)
    check_agreement([(data.target, labels) for labels in found])
    ours = [read(line)[0] for line in run([separation(rows, labels) for labels in found])]
    for i, score in enumerate([metrics.silhouette_score, metrics.calinski_harabasz_score]):
        assert np.argmax([scores[i] for scores in ours]) == np.argmax([score(rows, labels) for labels in found])


def test_noise_is_a_group_of_its_own():
    """The labels of DBSCAN as `kinds::marked` gives them: 0 for noise, where scikit-learn has -1."""
    rng = np.random.default_rng(907)
    rows, truth = datasets.make_moons(600, noise=0.08, random_state=1)
    rows = np.vstack([rows, rng.uniform(-3, 3, (60, 2))])
    truth = np.concatenate([truth, np.full(60, 2)])
    labels = DBSCAN(eps=0.15, min_samples=5).fit_predict(rows)
    assert (labels == -1).any()
    check_separation([(rows, labels + 1)])
    check_agreement([(truth, labels + 1)])


def test_equal_rows():
    """Distances of 0: within clusters, between them, and everywhere."""
    points = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 1.0]])
    cases = [(points[[0, 0, 1, 1]], [0, 0, 1, 1]), (points[[0, 0, 0, 0]], [0, 0, 1, 1]), (points[[0, 1, 0, 1, 2]], [0, 0, 1, 1, 2])]
    check_separation(cases)
    assert read(run([separation(*cases[0])])[0])[0] == [1.0, 1.0, 0.0]


def test_small_numbers_are_no_zeros():
    """scikit-learn's Davies-Bouldin score takes distances under 1e-8 for 0. Ours gives the same at any scale."""
    rng = np.random.default_rng(908)
    rows, labels = rng.normal(size=(50, 3)), rng.integers(0, 3, 50)
    plain, small = (read(line)[0] for line in run([separation(rows, labels), separation(rows * 2.0**-40, labels)]))
    same_bits(small, plain)
    assert metrics.davies_bouldin_score(rows * 2.0**-40, labels) == 0.0


def test_too_few_or_too_many_clusters():
    """scikit-learn raises an error in all of these cases."""
    rows = np.random.default_rng(909).normal(size=(4, 2))
    cases = [(rows, [0, 0, 0, 0]), (rows, [0, 1, 2, 3]), (rows, [0, 1, 1]), (rows, [0, 1, 1, 0, 0]), (rows[:1], [0]), (rows[:0], [])]
    for (some, labels), line in zip(cases, run([separation(*case) for case in cases])):
        assert read(line) == ([None] * 3, None)
        for score in (metrics.silhouette_score, metrics.calinski_harabasz_score, metrics.davies_bouldin_score):
            with pytest.raises(ValueError):
                score(some, labels)
    assert None not in read(run([separation(rows, [7, 7, 9, 8])])[0])[0]


def test_threads_change_nothing():
    rng = np.random.default_rng(910)
    for width in (3, 20):
        rows, labels = rng.normal(size=(1501, width)), rng.integers(0, 7, 1501)
        lines = run([separation(rows, labels, threads) for threads in (0, 1, 2, 3, 7, 8, 50)])
        assert len(set(lines)) == 1
        check_separation([(rows, labels)])
