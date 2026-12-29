"""No function has a precondition, so malformed input has to give an answer and not a crash or a hang."""

import numpy as np

from harness import SPECIAL, counts, matrix, run, to_word, vector


def test_malformed_input():
    rng = np.random.default_rng(80)

    def numbers(most=6):
        size = int(rng.integers(0, most))
        return rng.choice(SPECIAL, size=size) if rng.random() < 0.4 else rng.normal(size=size)

    def rows():
        """The rows have different lengths."""
        return matrix([numbers() for _ in range(rng.integers(0, 9))])

    def labels():
        """Some are not below the number of classes, and there may be too few or too many."""
        return counts(rng.integers(0, 6, int(rng.integers(0, 12))))

    def small():
        return int(rng.integers(0, 5))

    def number():
        return to_word(rng.choice([0.0, 1.0, -1.0, 1e-9, np.nan, np.inf]))

    makers = [
        lambda: f"standard_scaler {small()} {rows()}",
        lambda: f"min_max_scaler {small()} {number()} {number()} {rows()}",
        lambda: f"classification {small()} {labels()} {labels()}",
        lambda: f"regression {vector(numbers())} {vector(numbers())}",
        lambda: f"ridge {small()} {small()} {number()} {number()} {rows()} {vector(numbers(12))}",
        lambda: f"logistic {small()} {number()} {small()} {number()} {rows()} {labels()}",
        lambda: f"neighbors {small()} {small()} {small()} {rows()} {labels()} {vector(numbers())} {rows()}",
        lambda: f"nearest {2 * small()} {vector(numbers())}",
        lambda: f"labels {small()} {rows()} {rows()}",
        lambda: f"kmeans {small()} {small()} {small()} {number()} {rows()} {rows()}",
        lambda: f"kmeans-weighted {small()} {small()} {small()} {number()} {rows()} {rows()} {vector(numbers(12))}",
        lambda: f"bayes {small()} {small()} {number()} {rows()} {labels()} {rows()}",
        lambda: f"tree {small()} {small()} {small()} {small()} {small()} {small()} {to_word(rng.choice([0.0, 0.01, -1.0, np.nan, np.inf, 5e-324]))} {small()} {rows()} {labels()} {rows()}",
        lambda: f"tree-numbers {small()} {small()} {small()} {small()} {small()} {to_word(rng.choice([0.0, 0.01, -1.0, np.nan, np.inf, 5e-324]))} {small()} {rows()} {vector(numbers())} {vector(numbers())} {rows()}",
        lambda: f"class-steps {small()} {small()} {small()} {small()} {small()} {small()} {to_word(0.0)} {small()} {rows()} {labels()} {vector(numbers())}",
        lambda: f"number-steps {small()} {small()} {small()} {small()} {small()} {to_word(0.0)} {small()} {rows()} {vector(numbers())} {vector(numbers())}",
        lambda: f"step-candidates {small()} {vector(numbers())}",
        lambda: f"neighbors-close {small()} {small()} {small()} {rows()} {labels()} {vector(numbers())} {rows()}",
    ]
    for make in makers:
        requests = [make() for _ in range(500)]
        answers = run(requests)
        name, _, _ = requests[0].partition(" ")
        if name in ("standard_scaler", "ridge", "neighbors", "labels", "bayes"):
            # The way that takes one point at a time has to give the same, bit for bit.
            assert run([request.replace(name, f"{name}-each", 1) for request in requests]) == answers


def test_same_input_same_answer():
    rng = np.random.default_rng(81)
    x = rng.normal(size=(50, 3))
    labels = (x[:, 0] > 0).astype(int)
    requests = [f"logistic 3 {to_word(1)} 20 {to_word(1e-8)} {matrix(x)} {counts(labels)}", f"tree 3 2 4 1 2 3 {to_word(0.0)} 0 {matrix(x)} {counts(labels)} {matrix(x)}"]
    assert run(requests) == run(requests)


def test_malformed_rows_on_threads():
    """Many rows, of which some are too short, too long, or have a NaN. That turns the fast way off for all threads alike."""
    rng = np.random.default_rng(82)
    for spoil in ([], [1.0], [1.0, 2.0, 3.0, 4.0], [np.nan, 0.0, np.inf]):
        x = [list(row) for row in rng.normal(size=(17000, 3))]
        if spoil:
            for at in (0, 5000, 16999):
                x[at] = spoil
        rows, some = matrix(x), matrix(x[:40])
        labels, targets = counts(rng.integers(0, 5, 16000)), vector(rng.normal(size=16500))
        for request in (f"kmeans # 3 3 {to_word(0.0)} {matrix(x[:60])} {rows}", f"labels # {matrix(x[:60])} {rows}", f"neighbors # 3 4 {rows} {labels} {targets} {some}"):
            assert len(set(run([request.replace("#", str(threads)) for threads in (1, 2, 3, 4, 7)]))) == 1


def test_malformed_fits_on_threads():
    """The threads of a fit by least squares have to agree on what a short or a long row counts as, too."""
    rng = np.random.default_rng(83)
    x = [list(row) for row in rng.normal(size=(3000, 64))]
    for at, spoil in ((0, []), (700, [1.0]), (1500, [2.0] * 70), (2999, [3.0] * 40)):
        x[at] = spoil
    rest = f"64 {to_word(1.0)} {to_word(1e-8)} {matrix(x)} {vector(rng.normal(size=3000))}"
    lines = run([f"ridge {threads} {rest}" for threads in (1, 2, 3, 4)])
    assert len(set(lines)) == 1 and lines[0] != "none"
