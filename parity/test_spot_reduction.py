"""The directions that say the most about rows that are mostly zeros, against scikit-learn and against all singular values."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, random as random_sparse
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.decomposition import TruncatedSVD

from harness import SPECIAL, close, run, to_word
from spots import Reader, pairs, spots


def directions(rows, width, count, points=(), rounds=30, tolerance=1e-10, seed=0, threads=2):
    return f"directions {count} {rounds} {to_word(tolerance)} {seed} {threads} {width} {spots(rows)} {spots(points)}"


def read(line, width, points):
    answer = Reader(line)
    count = int(answer.next())
    return (answer.floats(count), answer.floats(count), answer.floats(1)[0], answer.floats(count, width), answer.floats(points, count))


def compare(line, table, count, points):
    """Against all singular values, by the definition. Where two are almost alike, their directions can be any of a plane."""
    full, width = table.toarray(), table.shape[1]
    lengths, variances, total, lines, changed = read(line, width, points)
    top = min(count, width)
    _, true, turns = np.linalg.svd(full, full_matrices=False)
    true = np.append(true, np.zeros(max(0, top - len(true))))
    close(lengths, true[:top], rtol=1e-9, atol=1e-7 * true[0])
    close(lines @ lines.T, np.eye(top), atol=1e-9)
    close(changed, full[:points] @ lines.T, atol=1e-9 * true[0])
    close(variances, (full @ lines.T).var(axis=0), atol=1e-9 * true[0] ** 2 / len(full))
    close(total, full.var(axis=0).sum(), rtol=1e-9, atol=1e-12 * true[0] ** 2)
    assert all(line[np.abs(line).argmax()] > 0 for line in lines)
    gaps = -np.diff(np.append(true, 0.0)) / true[0]
    for i in range(min(top, len(turns))):
        if gaps[i] > 1e-3 and (i == 0 or gaps[i - 1] > 1e-3):
            assert min(np.abs(lines[i] - turns[i]).max(), np.abs(lines[i] + turns[i]).max()) < 1e-6
    return lengths, variances, total, lines


def test_random_tables():
    data = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        size, width = int(rng.integers(2, 200)), int(rng.integers(1, 120))
        table = random_sparse(size, width, density=0.05 + 0.3 * rng.random(), random_state=seed, format="csr")
        table = table * 10.0 ** (seed % 5 - 2)
        if table.nnz:
            data.append((table.tocsr(), int(rng.integers(1, 12)), min(5, size)))
    lines = run([directions(pairs(table), table.shape[1], count, pairs(table[:points]), threads=1 + i % 3, seed=i)
                 for i, (table, count, points) in enumerate(data)])
    for line, one in zip(lines, data):
        compare(line, *one)


REAL = {"iris": load_iris, "wine": load_wine, "cancer": load_breast_cancer, "digits": load_digits}


@pytest.mark.parametrize("name", REAL)
def test_against_scikit_learn(name):
    table = csr_matrix(REAL[name]().data)
    count = min(6, table.shape[1])
    line = run([directions(pairs(table), table.shape[1], count, pairs(table[:20]))])[0]
    lengths, variances, total, lines = compare(line, table, count, 20)
    if count < table.shape[1]:
        theirs = TruncatedSVD(count, algorithm="arpack", tol=0).fit(table)
        close(lengths, theirs.singular_values_, rtol=1e-8)
        close(variances, theirs.explained_variance_, rtol=1e-8)
        close(variances / total, theirs.explained_variance_ratio_, rtol=1e-8)
        close(lines, theirs.components_, atol=1e-6)


def test_words_of_texts():
    rng = np.random.default_rng(1)
    topics = rng.gamma(0.2, size=(8, 1500)) / np.arange(1, 1501)
    topics /= topics.sum(axis=1, keepdims=True)
    table = csr_matrix(np.array([rng.multinomial(80, rng.dirichlet(np.full(8, 0.2)) @ topics) for _ in range(400)], dtype=float))
    line = run([directions(pairs(table), 1500, 20, pairs(table[:3]))])[0]
    lengths, _, _, _ = compare(line, table, 20, 3)
    # The quick way of scikit-learn, its default, misses some of the length. It is never greater.
    quick = TruncatedSVD(20, random_state=0).fit(table).singular_values_
    assert (quick <= lengths * (1 + 1e-9)).all()


def test_few_ranks():
    # Fewer directions than asked for have a length. The others are still 1 long and square to all.
    rng = np.random.default_rng(2)
    row = rng.random(40)
    tables = [np.outer(rng.random(30), row), np.zeros((4, 5)), np.eye(6), np.ones((3, 3)), np.diag([3.0, 3.0, 2.0, 2.0, 0.0])]
    for table in tables:
        sparse = csr_matrix(table)
        for count in (1, 3):
            line = run([directions(pairs(sparse), sparse.shape[1], count, pairs(sparse))])[0]
            if table.any():
                compare(line, sparse, count, len(table))
            else:
                lengths, variances, total, lines, _ = read(line, 5, 4)
                assert (lengths == 0).all() and (variances == 0).all() and total == 0
                close(lines @ lines.T, np.eye(count), atol=1e-12)


def test_sizes_of_numbers():
    # The items are divided by the greatest one, so that no square is too large or too small.
    rng = np.random.default_rng(3)
    table = np.where(rng.random((30, 10)) < 0.4, rng.normal(size=(30, 10)), 0.0)
    true = np.linalg.svd(table)[1][:3]
    for factor in (1e-200, 1e-100, 1e100, 1e200):
        lengths = read(run([directions(pairs(csr_matrix(table * factor)), 10, 3)])[0], 10, 0)[0]
        close(lengths, true * factor, rtol=1e-9)


def test_columns_outside_and_twice():
    # A column past the width doesn't count, and items of the same column count together.
    rows = [[(0, 1.0), (1, 2.0)], [(1, 3.0)], [(0, 1.5), (2, 1.0)]]
    other = [[(0, 1.0), (1, 1.5), (1, 0.5)], [(1, 3.0), (3, 7.0)], [(0, 1.5), (2, 1.0), (10**15, 2.0)]]
    one, two = (read(line, 3, 0) for line in run([directions(rows, 3, 2), directions(other, 3, 2)]))
    close(one[0], two[0], rtol=1e-12)
    close(one[3], two[3], atol=1e-12)


def test_threads_change_nothing_with_many_rows():
    """The rows are worked on in parts here, as many as there are for any number of threads."""
    table = random_sparse(9000, 60, density=0.08, random_state=9, format="csr")
    answers = run([directions(pairs(table), 60, 5, pairs(table[:40]), threads=threads) for threads in (1, 2, 4, 9)])
    assert len(set(answers)) == 1
    compare(answers[0], table, 5, 40)


def test_threads_change_nothing_and_seeds_little():
    table = random_sparse(300, 80, density=0.1, random_state=4, format="csr")
    answers = run([directions(pairs(table), 80, 4, pairs(table), threads=threads) for threads in (0, 1, 2, 5)])
    assert len(set(answers)) == 1 and answers[0] != "none"
    _, _, _, lines, changed = read(answers[0], 80, 300)
    close(changed, table.toarray() @ lines.T, atol=1e-12)
    # Many rows are changed in another way than few. Both take any column.
    points = [row + [(80 + i, np.nan if i == 7 else 2.0)] for i, row in enumerate(pairs(table))]
    many, few = (read(run([directions(pairs(table), 80, 4, some)])[0], 80, len(some))[4] for some in (points, points[:20]))
    assert np.array_equal(many[:20], few, equal_nan=True) and np.isnan(many[7]).all()
    close(np.delete(many, 7, axis=0), np.delete(changed, 7, axis=0), atol=1e-12)
    other = run([directions(pairs(table), 80, 4, pairs(table), seed=2**64 - 1)])[0]
    close(read(answers[0], 80, 300)[3], read(other, 80, 300)[3], atol=1e-7)


def test_impossible_directions():
    rows = [[(0, 1.0), (1, 2.0)], [(1, 3.0)], [(2, 1.0)]]
    wide = pairs(random_sparse(200, 150, density=0.2, random_state=5, format="csr"))
    none = [directions([], 3, 2), directions(rows, 3, 2, rounds=0), directions([[(0, np.nan)], [(1, 1.0)]], 3, 2),
            directions([[(0, np.inf)], [(1, 1.0)]], 3, 2), directions(rows, 3, 2, tolerance=np.nan), directions(wide, 150, 10, rounds=1)]
    assert run(none) == ["none"] * len(none)
    assert [read(line, 3, 0)[3].size for line in run([directions(rows, 3, 0), directions([[], []], 0, 2)])] == [0, 0]


def test_wild_numbers():
    rng = np.random.default_rng(6)
    tables = [[[(int(rng.integers(0, 5)), float(rng.choice(SPECIAL))) for _ in range(3)] for _ in range(5)] for _ in range(80)]
    assert len(run([directions(table, 4, 2, table, rounds=4) for table in tables])) == 80
