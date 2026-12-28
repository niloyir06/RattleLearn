"""Texts and rows with few items, for the requests of `cli`, and some real texts."""

import glob
import gzip
import inspect
import sys

import numpy as np

from harness import of_word, to_word


def raw(text):
    return text if isinstance(text, bytes) else text.encode()


def texts(items):
    return " ".join([str(len(items)), *("x" + raw(item).hex() for item in items)])


def spots(rows):
    """Rows as lists of pairs of a column and a value."""
    return " ".join([str(len(rows)), *(" ".join([str(len(row)), *(f"{at} {to_word(value)}" for at, value in row)]) for row in rows)])


def pairs(sparse):
    """The rows of a matrix of SciPy."""
    sparse = sparse.tocsr()
    sparse.sort_indices()
    return [list(zip(sparse.indices[a:b].tolist(), sparse.data[a:b].astype(float).tolist())) for a, b in zip(sparse.indptr, sparse.indptr[1:])]


class Reader:
    def __init__(self, line):
        self.words, self.at = line.split(), 0

    def next(self):
        self.at += 1
        return self.words[self.at - 1]

    def texts(self):
        return [bytes.fromhex(self.next()[1:]) for _ in range(int(self.next()))]

    def spots(self):
        return [[(int(self.next()), of_word(self.next())) for _ in range(int(self.next()))] for _ in range(int(self.next()))]

    def floats(self, *shape):
        return np.array([of_word(self.next()) for _ in range(int(np.prod(shape)))]).reshape(shape)

    def counts(self, size):
        return np.array([int(self.next()) for _ in range(size)], dtype=int)

    def rest(self):
        return self.words[self.at:]


def wordy(rng, count, vocabulary=400, most=80):
    """Texts whose words are about as common as in a language: the second one half as common as the first, and so on."""
    names = [f"w{int(i) * 7919 % 100003:x}" for i in range(vocabulary)]
    shares = 1 / np.arange(1, vocabulary + 1)
    return [" ".join(rng.choice(names, size=int(rng.integers(0, most)), p=shares / shares.sum())) for _ in range(count)]


def real_texts(package, most=400):
    """The documentation of a package's functions and classes."""
    __import__(package)
    found = {}
    for name, module in sorted(sys.modules.items()):
        if name.startswith(package) and module is not None:
            for _, item in sorted(vars(module).items(), key=lambda pair: pair[0]):
                if (inspect.isfunction(item) or inspect.isclass(item)) and str(getattr(item, "__module__", "")).startswith(package):
                    text = inspect.getdoc(item)
                    if text and len(text) > 200:
                        found[text] = None
    return list(found)[:most]


def documentation(most=250):
    """What each text of `real_texts` is about: NumPy, SciPy or scikit-learn."""
    items = [(text, label) for label, package in enumerate(("numpy", "scipy", "sklearn")) for text in real_texts(package, most)]
    return [text for text, _ in items], np.array([label for _, label in items])


def manuals(languages=("de", "fr", "es", "it", "pl", "ru"), files=30, size=800):
    """Pieces of the machine's manuals in several languages, if it has them."""
    found = []
    for label, language in enumerate(languages):
        for path in sorted(glob.glob(f"/usr/share/man/{language}/man*/*.gz"))[:files]:
            text = gzip.open(path).read().decode("utf-8", "ignore")
            found += [(text[at : at + size], label) for at in range(0, min(len(text), 4 * size), size)]
    return [text for text, _ in found], np.array([label for _, label in found], dtype=int)
