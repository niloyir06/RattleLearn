"""Finding out how many clusters there are, by the silhouettes of each candidate."""

import numpy as np
import pytest
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris, load_wine, make_blobs
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import test_kmeans as one_kmeans
from harness import close, counts, floats, matrix, ragged, run, same_bits, to_word

LINKAGES = ["ward", "average", "complete", "single"]


def request(x, sizes, tries=3, starts=2, seed=0, threads=1, rounds=300, tol=0.0, width=None):
    width = np.shape(x)[1] if width is None else width
    return f"kmeans-search {counts(sizes)} {rounds} {to_word(tol)} {tries} {starts} {seed} {threads} {width} {matrix(x)}"


def read(line, sizes, height):
    words, n = line.split(), len(sizes)
    scores, words = floats(" ".join(words[1 : n + 1])), [words[0], *words[n + 1 :]]
    labels = np.array(words[1 : 1 + n * height], dtype=int).reshape(n, height)
    return int(words[0]), scores, labels, floats(" ".join(words[1 + n * height :]))


def their_scores(x, labels):
    return [silhouette_score(x, some) if 1 < len(set(some)) < len(x) else np.nan for some in labels]


def best_of(scores):
    """The first of the greatest, where a NaN is the least."""
    return 0 if np.isnan(scores).all() else int(np.nanargmax(scores))


def test_each_candidate_is_a_fit_of_its_own():
    """The labels to the bit, and the scores as scikit-learn has them for these labels."""
    rng = np.random.default_rng(1100)
    for case in range(40):
        _, x = one_kmeans.blobs(rng)
        sizes = [int(size) for size in rng.integers(1, 9, int(rng.integers(1, 7)))]
        seed, threads = int(rng.integers(0, 100)), int(rng.choice([1, 4]))
        best, scores, labels, inertias = read(run([request(x, sizes, seed=seed, threads=threads)])[0], sizes, len(x))
        lines = run([one_kmeans.request(x, size, 3, seed, starts=2) for size in sizes])
        for size, line, mine, inertia in zip(sizes, lines, labels, inertias):
            centers, alone = one_kmeans.read(line, x, size)
            np.testing.assert_array_equal(mine, alone)
            close([inertia], [one_kmeans.inertia(centers, x)], rtol=1e-9)
        close(scores, their_scores(x, labels), rtol=1e-9)
        assert best == best_of(scores)


def test_the_right_number_is_found():
    """Clouds that are far from each other, as many as 2 to 8 of them."""
    for clusters in range(2, 9):
        x, truth = make_blobs(300, 3, centers=np.random.default_rng(clusters).permutation(np.indices((3, 3, 3)).reshape(3, -1).T)[:clusters] * 12.0,
                              random_state=clusters)
        sizes = list(range(2, 12))
        best, scores, labels, _ = read(run([request(x, sizes, starts=10, threads=4)])[0], sizes, len(x))
        assert sizes[best] == clusters and adjusted_mutual_info_score(truth, labels[best]) == pytest.approx(1)


@pytest.mark.parametrize("load", [load_iris, load_wine])
def test_real_data(load):
    """The same choice as scikit-learn's K-means gives with the same rule, and nearly the same scores."""
    x = StandardScaler().fit_transform(load().data)
    sizes = list(range(2, 9))
    best, scores, _, inertias = read(run([request(x, sizes, starts=20, threads=4)])[0], sizes, len(x))
    models = [KMeans(size, n_init=20, random_state=0).fit(x) for size in sizes]
    theirs = np.array([silhouette_score(x, model.labels_) for model in models])
    print(load.__name__, sizes[best], scores, theirs)
    assert best == np.argmax(theirs) and np.abs(scores - theirs).max() < 0.05
    assert (inertias <= np.array([model.inertia_ for model in models]) * 1.03).all()


@pytest.mark.parametrize("linkage", LINKAGES)
def test_cutting_a_hierarchy(linkage):
    rng = np.random.default_rng([1101, LINKAGES.index(linkage)])
    for _ in range(15):
        _, x = one_kmeans.blobs(rng)
        sizes = list(range(1, 11))
        line = floats_after(run([f"hierarchy-search {LINKAGES.index(linkage)} 1 {counts(sizes)} {matrix(x)}"])[0])
        theirs = their_scores(x, [AgglomerativeClustering(size, linkage=linkage).fit(x).labels_ for size in sizes])
        close(line[1], theirs, rtol=1e-9)
        assert line[0] == best_of(np.array(theirs))


def floats_after(line):
    first, _, rest = line.partition(" ")
    return int(first), floats(rest)


def test_odd_input():
    x = np.random.default_rng(1102).normal(size=(5, 2))
    assert run([request(x, [])])[0].split() == ["0"]
    # One cluster, or one for each row, has no silhouette. Any other candidate is better.
    best, scores, _, _ = read(run([request(x, [1, 5, 2, 5])])[0], [1, 5, 2, 5], 5)
    assert best == 2 and list(np.isnan(scores)) == [True, True, False, True]
    best, scores, _, _ = read(run([request(x, [1, 5])])[0], [1, 5], 5)
    assert best == 0 and np.isnan(scores).all()
    # Two that are the same: the first is taken.
    best, scores, _, _ = read(run([request(x, [1, 2, 2])])[0], [1, 2, 2], 5)
    assert best == 1 and scores[1] == scores[2]
    rng = np.random.default_rng(1103)
    lines = []
    for _ in range(200):
        rows, sizes = ragged(rng, rng.normal(size=(int(rng.integers(0, 9)), 3)), 3), rng.integers(0, 6, int(rng.integers(0, 4)))
        lines.append(request(rows, sizes, tries=int(rng.integers(0, 3)), starts=int(rng.integers(0, 3)), rounds=5, width=3))
    first = run(lines)
    assert len(first) == len(lines) and first == run(lines)


def test_threads_change_nothing():
    _, x = one_kmeans.blobs(np.random.default_rng(1104), height=700, width=4, clusters=5)
    one, many = run([request(x, [2, 3, 5, 9], threads=threads) for threads in (1, 7)])
    assert one == many
