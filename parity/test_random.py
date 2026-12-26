"""The random numbers, against NumPy's `RandomState`."""

import numpy as np
import pytest

from harness import counts, of_word, run, vector

SEEDS = [0, 1, 7, 42, 12345, 2**31, 2**32 - 1]
LIMITS = [2, 3, 4, 5, 7, 8, 9, 100, 255, 256, 257, 10**6, 2**31, 2**31 + 1, 2**32 - 1, 2**32]


@pytest.mark.parametrize("seed", SEEDS)
def test_same_numbers_as_numpy(seed):
    """700 words are more than the generator's state, so each word of it is replaced at least once."""
    size, items = 100 + seed % 50, np.random.default_rng(seed).normal(size=33)
    [line] = run([f"random {seed} {counts(LIMITS)} {size} {vector(items)}"])
    words = line.split()
    theirs = np.random.RandomState(seed)
    assert [int(word) for word in words[:700]] == list(theirs._bit_generator.random_raw(700))
    assert [of_word(word) for word in words[700:705]] == list(theirs.random_sample(5))
    at = 705 + len(LIMITS)
    assert [int(word) for word in words[705:at]] == [theirs.randint(limit) for limit in LIMITS]
    assert [int(word) for word in words[at : at + size]] == list(theirs.permutation(size))
    shuffled = items.copy()
    theirs.shuffle(shuffled)
    assert [of_word(word) for word in words[at + size : -1]] == list(shuffled)
    assert int(words[-1]) == theirs._bit_generator.random_raw()


def test_small_limits_and_lists():
    """0 and 1 leave no choice, so nothing is drawn. Neither does an order of 0 rows or 1 row."""
    [line] = run([f"random 5 {counts([0, 1, 0])} 1 {vector([])}"])
    words, theirs = line.split(), np.random.RandomState(5)
    theirs._bit_generator.random_raw(700)
    theirs.random_sample(5)
    assert words[705:-1] == ["0", "0", "0", "0"]
    assert int(words[-1]) == theirs._bit_generator.random_raw()


def test_a_limit_above_32_bits_counts_as_the_greatest():
    lines = run([f"random 9 {counts([limit])} 0 {vector([])}" for limit in (2**32, 2**32 + 1, 2**63, 2**64 - 1)])
    assert len(set(lines)) == 1
