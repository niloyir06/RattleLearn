"""K-means, against scikit-learn's from the same first centers."""

import warnings

import numpy as np
from sklearn import datasets
from sklearn.cluster import KMeans

from harness import close, matrix, of_word, plain_distance, ragged, run, same_bits, to_word, wild
from lloyd import one_round, rounds_of


def request(x, start, rounds, threads=1, limit=0.0):
    return f"kmeans {threads} {x.shape[1]} {rounds} {to_word(limit)} {matrix(start)} {matrix(x)}"


def parts(line, x, start):
    words, cells = line.split(), start.size
    centers = np.array([of_word(word) for word in words[1 : 1 + cells]]).reshape(start.shape)
    labels = np.array(words[1 + cells :], dtype=int)
    assert len(labels) == len(x)
    return of_word(words[0]), centers, labels


def check(x, start, line):
    inertia, centers, labels = parts(line, x, start)
    theirs = KMeans(len(start), init=start, n_init=1, algorithm="lloyd", tol=0, max_iter=1000).fit(x)
    np.testing.assert_array_equal(labels, theirs.labels_)
    close(centers, theirs.cluster_centers_, rtol=1e-10, atol=1e-10)
    close(inertia, theirs.inertia_, rtol=1e-10, atol=1e-10)


def test_kmeans():
    rng = np.random.default_rng(40)
    cases = []
    for _ in range(60):
        k, width, height = int(rng.integers(1, 6)), int(rng.integers(1, 5)), int(rng.integers(20, 120))
        x = rng.normal(size=(k, width))[rng.integers(0, k, height)] * 3 + rng.normal(size=(height, width))
        cases.append((x, x[rng.choice(height, k, replace=False)]))
    for (x, start), line in zip(cases, run([request(x, start, 100) for x, start in cases])):
        check(x, start, line)


def test_real_data():
    x = datasets.load_iris().data
    start = x[[0, 60, 120]]
    check(x, start, run([request(x, start, 60)])[0])


def test_each_round_is_a_round_of_lloyd():
    """Against plain NumPy, also before it settles."""
    rng = np.random.default_rng(41)
    x = rng.normal(size=(60, 2))
    start = x[:4]
    centers = start.copy()
    for rounds, line in enumerate(run([request(x, start, rounds) for rounds in range(12)])):
        owners = ((x[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        _, ours, labels = parts(line, x, start)
        close(ours, centers, rtol=1e-12, atol=1e-13)
        np.testing.assert_array_equal(labels, owners)
        centers = np.array([x[owners == c].mean(axis=0) for c in range(4)])


def test_clusters_without_rows_get_far_ones():
    """Some of the centers are so far away that no row belongs to them. scikit-learn leaves open which of them gets which row."""
    rng = np.random.default_rng(39)
    requests, cases = [], []
    for case in range(80):
        k, bare = int(rng.integers(1, 5)), 1 + case % 3
        x = rng.normal(size=(k, 3))[rng.integers(0, k, 150)] * 4 + rng.normal(size=(150, 3))
        start = np.vstack([x[:k], rng.normal(size=(bare, 3)) + 1e4])[rng.permutation(k + bare)]
        assert one_round(x, start)[1] == bare
        for rounds in (1, 2, 3, 300):
            cases.append((x, start, rounds, bare))
            requests.append(request(x, start, rounds, threads=1 + case % 2))
    for (x, start, rounds, bare), line in zip(cases, run(requests)):
        inertia, centers, labels = parts(line, x, start)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = KMeans(len(start), init=start, n_init=1, algorithm="lloyd", tol=0, max_iter=rounds).fit(x)
        order = ((centers[:, None] - theirs.cluster_centers_) ** 2).sum(axis=2).argmin(axis=1)
        assert sorted(order) == list(range(len(start))) and (bare > 1 or (order == np.arange(len(start))).all())
        close(centers, theirs.cluster_centers_[order], rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(order[labels], theirs.labels_)
        close(inertia, theirs.inertia_, rtol=1e-9)
        assert rounds < 300 or len(set(labels)) == len(start)


def test_rows_on_their_centers_stay():
    """With more clusters than places, no row is away from its center, and the other centers stay where they are."""
    x = np.repeat([[1.0, 2.0], [3.0, 4.0]], 4, axis=0)
    start = np.array([[9.0, 9.0], [1.0, 2.0], [3.0, 4.0], [1.0, 2.0]])
    _, centers, labels = parts(run([request(x, start, 50)])[0], x, start)
    assert centers.tolist() == start.tolist() and labels.tolist() == [1] * 4 + [2] * 4
    # Here only one row is away from its center, so only the first of the two clusters gets one.
    x[0] = [1.0, 2.5]
    _, centers, _ = parts(run([request(x, np.array([[9.0, 9.0], [1.0, 2.0], [3.0, 4.0], [8.0, 9.0]]), 1)])[0], x, start)
    assert centers.tolist() == [[1.0, 2.5], [1.0, 2.0], [3.0, 4.0], [8.0, 9.0]]


def test_a_limit_ends_the_rounds():
    """At the limit itself, just below it, and far above."""
    rng = np.random.default_rng(38)
    for case in range(12):
        x = rng.normal(size=(120, 2))
        start = np.vstack([x[:4], [[50.0, 50.0]]][: 1 + case % 2])
        steps = [start.tolist()]
        for _ in range(8):
            steps.append(one_round(x, steps[-1])[0])
        shifts = [sum(plain_distance(new, old) for new, old in zip(b, a)) for a, b in zip(steps, steps[1:])]
        for limit in (shifts[3], np.nextafter(shifts[3], 0), shifts[1], 1e9, -1.0, np.nan):
            ours = parts(run([request(x, start, 8, limit=limit)])[0], x, start)[1]
            same_bits(ours.ravel(), np.ravel(rounds_of(x, start, 8, limit=limit)))


def test_inertia_never_grows():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(150, 3))
    values = [of_word(line.split()[0]) for line in run([request(x, x[:6], rounds) for rounds in range(25)])]
    assert (np.diff(values) <= 1e-12 * values[0]).all() and values[-1] < values[0]


def test_many_rows_at_once():
    """The fast way takes 4 rows and 8 centers at a time. Of equally near centers it has to choose the first, as the slow way does."""
    rng = np.random.default_rng(43)
    pairs, nearest = [], []
    for case in range(200):
        width, height, k = int(rng.integers(1, 6)), int(rng.choice([1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 256, 300])), int(rng.integers(1, 26))
        # Few different values, so that many distances are equal.
        x, centers = (rng.integers(-2, 3, (rows, width)).astype(float) for rows in (height, k))
        nearest.append(((x[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1))
        pairs += [f"{name} 1 {matrix(centers)} {matrix(x)}" for name in ("labels", "labels-each")]
    lines = run(pairs)
    for fast, slow, theirs in zip(lines[::2], lines[1::2], nearest):
        assert fast == slow
        np.testing.assert_array_equal([int(word) for word in fast.split()], theirs)


def test_many_rows_in_each_cluster():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(5, 3))[rng.integers(0, 5, 700)] * 4 + rng.normal(size=(700, 3))
    check(x, x[:5], run([request(x, x[:5], 200)])[0])


def test_rounds_are_their_definition_to_the_bit():
    """Against the plainest code: the sum of a cluster's rows in their order, over how many there are."""
    rng = np.random.default_rng(45)
    cases = []
    for _ in range(60):
        height, width, k = int(rng.choice([5, 63, 64, 65, 130])), int(rng.integers(1, 6)), int(rng.choice([1, 2, 7, 8, 9, 16, 17]))
        x = rng.normal(size=(height, width)) * 3
        # Many of these centers have no rows at first.
        cases.append((x, rng.normal(size=(k, width)) * 6))
    rounds, bare = 3, 0
    for (x, start), line in zip(cases, run([request(x, start, rounds) for x, start in cases])):
        centers = start
        for _ in range(rounds):
            centers, count = one_round(x, centers)
            bare += count
        same_bits(parts(line, x, start)[1].ravel(), np.ravel(centers))
    assert bare > 100


def test_ragged_and_special_rows():
    """Rows and centers of other lengths and with NaNs: distances reach to the shorter one's end, and a NaN is never less."""
    rng = np.random.default_rng(46)
    requests, expected = [], []
    for _ in range(120):
        height, width, k = int(rng.integers(1, 12)), int(rng.integers(1, 6)), int(rng.integers(1, 18))
        rows, centers = (ragged(rng, wild(rng, size, width), width) for size in (height, k))
        requests.append(f"labels 1 {matrix(centers)} {matrix(rows)}")
        owners = []
        for row in rows:
            with np.errstate(all="ignore"):
                reaches = [plain_distance(row, center) for center in centers]
            best = 0
            for c in range(1, k):
                if reaches[c] < reaches[best]:
                    best = c
            owners.append(best)
        expected.append(owners)
    for line, owners in zip(run(requests), expected):
        assert [int(word) for word in line.split()] == owners


def lloyd(x, centers, rounds, size=1024):
    """The library's definition in NumPy: a sum adds up each 1,024 rows, and then these sums."""
    for _ in range(rounds):
        owners = np.stack([np.add.accumulate((x - center) ** 2, axis=1)[:, -1] for center in centers]).argmin(axis=0)
        moved = centers.copy()
        for c in range(len(centers)):
            pieces = [x[at : at + size][owners[at : at + size] == c] for at in range(0, len(x), size)]
            total = np.zeros(x.shape[1])
            for piece in pieces:
                # `accumulate` adds one after the other, which `sum` doesn't. The first item is added to 0.
                total = total + (np.add.accumulate(piece + 0.0, axis=0)[-1] if len(piece) else 0.0)
            if (owners == c).any():
                moved[c] = total / (owners == c).sum()
        centers = moved
    return centers


def test_sums_are_taken_piece_by_piece():
    """Next to each multiple of a piece's 1,024 rows, to the bit."""
    rng = np.random.default_rng(47)
    cases = [(rng.normal(size=(height, 3)) * 3, rng.normal(size=(4, 3)) * 3) for height in (1023, 1024, 1025, 2047, 2048, 2049, 3100)]
    for (x, start), line in zip(cases, run([request(x, start, 4) for x, start in cases])):
        same_bits(parts(line, x, start)[1].ravel(), lloyd(x, start, 4).ravel())


def test_threads_change_no_bit():
    """A thread needs 655,360 products to be worth its start. Here a row has 128 of them, so that is 5,120 rows.

    These sizes give work to 1, 2, 3 and more threads."""
    rng = np.random.default_rng(48)
    for height in (5119, 10239, 10240, 10241, 15360, 16300, 42000):
        x = rng.normal(size=(16, 8))[rng.integers(0, 16, height)] * 2 + rng.normal(size=(height, 8))
        start, sizes = x[:16], [0, 1, 2, 3, 4, 5, 8, 100]
        lines = run([request(x, start, 3, threads) for threads in sizes] + [f"labels {threads} {matrix(start)} {matrix(x)}" for threads in sizes])
        assert len(set(lines[: len(sizes)])) == 1 and len(set(lines[len(sizes) :])) == 1
        _, centers, labels = parts(lines[0], x, start)
        same_bits(centers.ravel(), lloyd(x, start, 3).ravel())
        np.testing.assert_array_equal(labels, ((x[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1))


def test_many_rows_on_threads_against_scikit_learn():
    rng = np.random.default_rng(49)
    x = rng.normal(size=(8, 12))[rng.integers(0, 8, 30000)] * 3 + rng.normal(size=(30000, 12))
    check(x, x[:8], run([request(x, x[:8], 300, 4)])[0])
