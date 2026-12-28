"""Word counts and TF-IDF against scikit-learn's, on made-up and on real texts. Rows with few items against full ones."""

import math
import re
import unicodedata
import warnings
from collections import Counter

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer

from harness import close, floats, fma, matrix, of_word, ragged, run, same_bits, vector, wild
from spots import Reader, manuals, pairs, real_texts, spots, texts, wordy

ALL = 2**64 - 1


def reading(lowers=True, least=2, stops=(), shortest=1, longest=1):
    return f"{int(lowers)} {least} {texts(stops)} {shortest} {longest}"


def dictionary(train, test, threads=1, least_texts=1, most_texts=ALL, most_words=ALL, **how):
    return f"dictionary {threads} {reading(**how)} {least_texts} {most_texts} {most_words} {texts(train)} {texts(test)}"


def compare(train, test, threads=1, least_texts=1, most_texts=ALL, **how):
    """The same words in the same order, and the same counts."""
    answer = Reader(run([dictionary(train, test, threads, least_texts, most_texts, **how)])[0])
    stops, pattern = how.get("stops"), r"(?u)\b" + r"\w" * how.get("least", 2) + r"+\b"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = CountVectorizer(
            lowercase=how.get("lowers", True), token_pattern=pattern, stop_words=list(stops) if stops else None,
            ngram_range=(how.get("shortest", 1), how.get("longest", 1)), min_df=least_texts, max_df=min(most_texts, len(train)),
        ).fit(train)
        rows = pairs(theirs.transform(test))
    names = theirs.get_feature_names_out().tolist()
    assert [word.decode() for word in answer.texts()] == names
    assert answer.spots() == rows
    assert not answer.rest()
    return names


LETTERS = "aAbBzZ09__éÉßñÑÿÀÖ×÷ÞàªµºŁłĘęŽžŸĿıſŉΑαΩωΆάΏώЀѐАаЯяЖ"
OTHERS = "  \t\n.,;-'\"()|/\u00a0«»¿¡§°²¾\u2013\u2014\u2018\u2019\u201c\u201d\u2026\u2003\u203f\u2060、。「」中文字かカ한글😀❤\ufe0f∞→€\u0301"


def made_up(rng, count, most=60):
    signs = list(LETTERS * 3 + OTHERS)
    return ["".join(rng.choice(signs, size=int(rng.integers(0, most)))) for _ in range(count)]


# ---- Words


@pytest.mark.parametrize("seed", range(4))
def test_words_of_all_kinds_of_characters(seed):
    rng = np.random.default_rng(seed)
    for _ in range(15):
        train, test = made_up(rng, 25) + ["ab"], made_up(rng, 10)
        compare(train, test, lowers=bool(rng.integers(0, 2)), least=int(rng.integers(1, 4)) if seed else 2)


def test_every_character_of_the_covered_blocks():
    # Each between two letters, so that a sign splits a word, and in both cases. After U+03AB, Greek capitals are rare.
    # A few code points stand for nothing.
    codes = [*range(0x20, 0x250), *range(0x300, 0x370), *range(0x370, 0x400), *range(0x400, 0x430), *range(0x430, 0x460), *range(0x2000, 0x20D0), *range(0x20D0, 0x2100), *range(0x2190, 0x2460), *range(0x2500, 0x2C00),
             *range(0x3000, 0x3004), *range(0x3008, 0x3012), *range(0xFE00, 0xFE40), *range(0x1F300, 0x1FB00)]
    lines, expected = [], []
    for lowers in (True, False):
        text = [f"xy{chr(code)}zw" for code in codes]
        lines.append(f"terms {reading(lowers=lowers)} {texts(text)}")
        expected.append([re.findall(r"(?u)\b\w\w+\b", item.lower() if lowers else item) for item in text])
    differ = set()
    for line, want in zip(run(lines), expected):
        answer = Reader(line)
        for code, words in zip(codes, want):
            if [word.decode() for word in answer.texts()] != words:
                differ.add(code)
    # What the documentation says: no lower case past U+017F but for Greek and Cyrillic, and none of U+0130, which has two characters, and no signs in the other blocks.
    listed = {code for code in differ if code == 0x130 or 0x180 <= code < 0x250 or 0x370 <= code < 0x400 or unicodedata.category(chr(code)) == "Cn"}
    assert len(listed) < 200
    assert differ == listed, [hex(code) for code in differ - listed]
    assert not any(0x391 <= code <= 0x3AB and code != 0x3A2 for code in differ)


def test_bytes_that_are_no_text():
    rng = np.random.default_rng(5)
    noise = [bytes(rng.integers(0, 256, size=int(rng.integers(0, 40))).tolist()) for _ in range(300)]
    noise += [b"\xc3", b"ab\xe2", b"ab\xe2\x80", b"\xe2\x80\xc3\x89", b"\xff" * 20, b"", b"\x00\x00ab\x00"]
    answer = Reader(run([dictionary(noise, noise)])[0])
    words = answer.texts()
    assert words == sorted(set(words)) and len(answer.spots()) == len(noise)


@pytest.mark.parametrize("threads", [1, 2, 3, 8])
def test_counts(threads):
    rng = np.random.default_rng(10 + threads)
    for count in (1, 2, 7, 60, 200):
        compare(wordy(rng, count) + ["the last one"], wordy(rng, 40, 500), threads)


def test_terms_of_several_words():
    rng = np.random.default_rng(20)
    train, test = wordy(rng, 60, 60) + ["one", "one two", ""], wordy(rng, 20, 80) + ["one", ""]
    for shortest, longest in ((1, 2), (2, 2), (1, 3), (2, 5), (3, 90)):
        compare(train, test, 2, shortest=shortest, longest=longest)


def test_stop_words():
    rng = np.random.default_rng(21)
    train, test = real_texts("numpy", 80), real_texts("sklearn", 30)
    english = sorted(ENGLISH_STOP_WORDS)
    names = compare(train, test, stops=english)
    assert "the" not in names and compare(train, test, stops=rng.permutation(english).tolist(), longest=2)
    compare(train, test, stops=["array", "array", "zz"], lowers=False)


def test_limits():
    rng = np.random.default_rng(22)
    train, test = wordy(rng, 120), wordy(rng, 30)
    for least, most in ((2, ALL), (5, 60), (1, 10), (1, 119), (30, 120), (0, 50)):
        compare(train, test, 2, max(least, 1), most)
    # No word left is not an error here.
    answer = Reader(run([dictionary(train, test, least_texts=121)])[0])
    assert answer.texts() == [] and answer.spots() == [[]] * len(test)


def test_the_most_common_words():
    rng = np.random.default_rng(23)
    train = wordy(rng, 80, 150) + ["zz yy xx"]
    tokens = [re.findall(r"\w\w+", text) for text in train]
    total, often = Counter(word for words in tokens for word in words), Counter(word for words in tokens for word in set(words))
    for limit in (0, 1, 2, 10, 50, 100, len(total) - 1, len(total), 5000):
        for least, most in ((1, ALL), (2, ALL), (3, 40)):
            left = [word for word in total if least <= often[word] <= most]
            # Of two words that are equally common, the first one of the dictionary stays. scikit-learn leaves that open.
            want = sorted(sorted(left, key=lambda word: (-total[word], word))[:limit])
            answer = Reader(run([dictionary(train, train[:9], 1, least, most, limit)])[0])
            assert [word.decode() for word in answer.texts()] == want
            assert answer.spots() == [sorted((want.index(word), float(n)) for word, n in Counter(words).items() if word in want) for words in tokens[:9]]


def test_a_list_of_words_that_is_not_in_order():
    rng = np.random.default_rng(24)
    test = wordy(rng, 30, 40)
    names = sorted({word for text in test for word in text.split()})
    for words in (names, rng.permutation(names).tolist(), names + names, ["zz", "aa", "zz"], []):
        want = [sorted((words.index(word), float(n)) for word, n in Counter(text.split()).items() if word in words) for text in test]
        assert Reader(run([f"counts_of 2 {reading()} {texts(words)} {texts(test)}"])[0]).spots() == want


@pytest.mark.parametrize("package", ["numpy", "sklearn", "scipy"])
def test_real_texts(package):
    items = real_texts(package)
    assert len(items) > 100
    names = compare(items[::2], items[1::2], 4)
    assert len(names) > 1500
    compare(items[::2], items[1::2], 4, 2, len(items) // 4, longest=2, stops=sorted(ENGLISH_STOP_WORDS))


def test_real_texts_in_other_languages():
    # French, Spanish and Italian have capitals with accents, Russian has other ones.
    items, _ = manuals()
    if not items:
        pytest.skip("no manuals here")
    names = compare(items[::2], items[1::2], 4)
    assert any(name > "\u0430" for name in names)


# ---- TF-IDF


@pytest.mark.parametrize("smooth", [True, False])
@pytest.mark.parametrize("sublinear", [True, False])
def test_tfidf(smooth, sublinear):
    rng = np.random.default_rng(30)
    for items in (wordy(rng, 100), real_texts("numpy", 60)):
        table = CountVectorizer().fit_transform(items)
        width = table.shape[1]
        train, test = table[:70], table[30:]
        for unit in (True, False):
            for rarity in (True, False):
                line = f"tfidf {int(rarity)} {int(smooth)} {int(sublinear)} {int(unit)} {width} {spots(pairs(train))} {spots(pairs(test))}"
                answer = Reader(run([line])[0])
                factors = [of_word(answer.next()) for _ in range(width)]
                mine = answer.spots()
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    theirs = TfidfTransformer(norm="l2" if unit else None, use_idf=rarity, smooth_idf=smooth, sublinear_tf=sublinear).fit(train)
                    if rarity:
                        close(factors, theirs.idf_, rtol=1e-14)
                    if not smooth and rarity and unit:
                        continue  # A word of no text has an infinite factor, and then a row has no length.
                    want = pairs(theirs.transform(test))
                assert [[at for at, _ in row] for row in mine] == [[at for at, _ in row] for row in want]
                close([value for row in mine for _, value in row], [value for row in want for _, value in row], rtol=1e-13)


def test_tfidf_of_rows_without_words():
    line = f"tfidf 1 1 0 1 3 {spots([[], [(1, 2.0)]])} {spots([[], [(0, 0.0)], [(1, 3.0), (7, 2.0)]])}"
    answer = Reader(run([line])[0])
    close([of_word(answer.next()) for _ in range(3)], [math.log(3) + 1, math.log(1.5) + 1, math.log(3) + 1], rtol=1e-15)
    assert answer.spots() == [[], [(0, 0.0)], [(1, 1.0), (7, 0.0)]]


# ---- Rows with few items


def test_sparse_rows_by_definition():
    rng = np.random.default_rng(40)
    lines, wants = [], []
    for _ in range(150):
        height, width = int(rng.integers(0, 6)), int(rng.integers(1, 9))
        rows = ragged(rng, np.where(rng.random((height, width)) < 0.5, 0.0, wild(rng, height, width)), width)
        weights, factors = wild(rng, 1, int(rng.integers(0, width + 2)))[0], wild(rng, 1, int(rng.integers(0, height + 2)))[0]
        lines.append(f"spots {width} {matrix(rows)} {vector(weights)} {vector(factors)}")
        kept = [[(at, float(value)) for at, value in enumerate(row) if value != 0] for row in rows]
        dots, sums, lengths = [], [float(weight) for weight in weights], []
        for row in kept:
            total = square = 0.0
            for at, value in row:
                total, square = fma(value, weights[at] if at < len(weights) else 0.0, total), fma(value, value, square)
            dots.append(total)
            lengths.append(math.sqrt(square))
        for factor, row in zip(factors, kept):
            for at, value in row:
                if at < len(sums):
                    sums[at] = fma(factor, value, sums[at])
        wants.append((kept, dots, sums, [sum(at == j for row in kept for at, _ in row) for j in range(width)], lengths))
    for line, (kept, dots, sums, holders, lengths) in zip(run(lines), wants):
        answer, width = Reader(line), len(holders)
        found = answer.spots()
        assert [[at for at, _ in row] for row in found] == [[at for at, _ in row] for row in kept]
        same_bits([value for row in found for _, value in row] or [0.0], [value for row in kept for _, value in row] or [0.0])
        for row in kept:
            same_bits([of_word(answer.next()) for _ in range(width)], [dict(row).get(j, 0.0) for j in range(width)])
        for want in (dots, sums):
            if want:
                same_bits([of_word(answer.next()) for _ in want], want)
        assert [int(answer.next()) for _ in holders] == holders
        if lengths:
            same_bits([of_word(answer.next()) for _ in lengths], lengths)
        assert not answer.rest()


def test_sparse_products_against_scipy():
    rng = np.random.default_rng(41)
    table = np.where(rng.random((60, 200)) < 0.95, 0.0, rng.normal(size=(60, 200)))
    weights, factors = rng.normal(size=200), rng.normal(size=60)
    answer = Reader(run([f"spots 200 {matrix(table)} {vector(weights)} {vector(factors)}"])[0])
    assert answer.spots() == pairs(csr_matrix(table))
    values = floats(" ".join(answer.rest()[: 60 * 200 + 60 + 200]))
    close(values[: 60 * 200].reshape(60, 200), table)
    close(values[60 * 200 : 60 * 200 + 60], csr_matrix(table) @ weights, atol=1e-13)
    close(values[60 * 200 + 60 :], weights + csr_matrix(table).T @ factors, atol=1e-13)
