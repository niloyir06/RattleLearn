"""Reading CSV files, against Python's `csv` and pandas, and models that are kept in files, against scikit-learn's pipelines."""

import csv
import io
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from harness import of_word, run

MISSING = {"", "NA", "N/A", "n/a", "#N/A", "<NA>", "null", "NULL", "None"}


def value(text):
    """What a cell should mean: a float, or the text itself."""
    try:
        text.encode("ascii")
        if "_" not in text:
            return float(text.strip(" ")) if text.strip(" ") == text.strip() else text
    except ValueError:
        pass
    return float("nan") if text in MISSING else text


def read(tmp_path, texts, comma=",", names=True):
    """What the library reads from each text: an error, or names, cells, the texts of each column and the coded table."""
    requests = []
    for index, text in enumerate(texts):
        path = tmp_path / f"{index}.csv"
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        requests.append(f"sheet {path} {ord(comma)} {int(names)}")
    return [parse(line) for line in run(requests)]


def parse(line):
    if line == "quote" or line.startswith("width"):
        return line
    words = iter(line.split())
    text = lambda word: bytes.fromhex(word[1:]).decode(errors="surrogateescape")
    width, names, height = (int(next(words)) for _ in range(3))
    header = [text(next(words)) for _ in range(names)]
    cells = [next(words) for _ in range(width * height)]
    cells = [text(word) if word[0] == "t" else of_word(word) for word in cells]
    rows = [cells[i * width:(i + 1) * width] for i in range(height)]
    levels = [[text(next(words)) for _ in range(int(next(words)))] for _ in range(width)]
    table = np.array([of_word(next(words)) for _ in range(width * height)]).reshape(height, width)
    return header, rows, levels, table


def same(ours, theirs):
    assert len(ours) == len(theirs)
    for one, other in zip(ours, theirs):
        assert len(one) == len(other)
        for a, b in zip(one, other):
            if isinstance(b, float):
                assert isinstance(a, float) and (a == b or (a != a and b != b)), (a, b)
            else:
                assert a == b


def some_cell(rng):
    kind = rng.integers(0, 12)
    if kind < 3:
        return repr(float(rng.normal() * 10.0 ** rng.integers(-300, 300)))
    if kind < 5:
        return str(int(rng.integers(-1000, 1000)))
    if kind == 5:
        return str(rng.choice(sorted(MISSING)))
    if kind == 6:
        return str(rng.choice(["nan", "-inf", "Infinity", "1e5", ".5", "5.", " 7 ", "1e", "--1", "0x10", "1e400", "-0", "+3", "1.2.3", "1 2", "e5", "."]))
    letters = list('ab ,"\'\n\r;é\u4e2d😀|\t')
    return "".join(rng.choice(letters, size=rng.integers(0, 8)))


def test_cells_as_python_reads_them(tmp_path):
    rng = np.random.default_rng(1)
    texts, expected = [], []
    for index in range(400):
        width, height = int(rng.integers(1, 6)), int(rng.integers(1, 12))
        table = [[some_cell(rng) for _ in range(width)] for _ in range(height + 1)]
        out = io.StringIO()
        quoting = csv.QUOTE_ALL if index % 3 == 0 else csv.QUOTE_MINIMAL
        csv.writer(out, quoting=quoting, lineterminator="\r\n" if index % 2 else "\n").writerows(table)
        text = out.getvalue()
        texts.append(text if index % 5 else text.rstrip("\r\n") if table[-1][-1][-1:] not in ("\n", "\r") else text)
        # A line with nothing on it is no row, but one with an empty pair of quotes is.
        rows = [row for row in csv.reader(io.StringIO(texts[-1], newline="")) if row]
        expected.append((rows[0] if rows else [], [[value(cell) for cell in row] for row in rows[1:]]))
    for ours, (header, rows), text in zip(read(tmp_path, texts), expected, texts):
        if isinstance(ours, str):
            assert any(len(row) != len(header) for row in rows), text
            continue
        assert ours[0] == header, text
        same(ours[1], rows)


def test_long_texts_in_pieces(tmp_path):
    """Long enough for threads. Many line breaks stand in quotes, so that pieces begin at wrong places."""
    rng = np.random.default_rng(6)
    texts, expected = [], []
    for share in [0.0, 0.01, 0.3, 0.95]:
        for end in ["\n", "\r\n", ""]:
            cells = np.array(["1.5", "x", "", "say \"hi\"", "a,b", "7"])
            table = rng.choice(cells, size=(6000, 4)).tolist()
            for row in table:
                if rng.random() < share:
                    row[int(rng.integers(0, 4))] = "one\n2,3,4,5\n\n\"\n" * int(rng.integers(1, 9))
            if share == 0.3:
                table[3000][2] = "\n1,2,3,4" * 20000
            out = io.StringIO()
            csv.writer(out, lineterminator=end or "\n").writerows([list("abcd"), *table])
            texts.append(out.getvalue() if end else out.getvalue()[:-1])
            expected.append([[value(cell) for cell in row] for row in table])
    for ours, rows in zip(read(tmp_path, texts), expected):
        same(ours[1], rows)
    # Trouble far into a long text.
    whole = texts[0].splitlines(keepends=True)
    assert len(texts[0]) > 65536
    broken = ["".join(whole[:5000]) + "1,2,3\n" + "".join(whole[5000:]), "".join(whole[:5000]) + '1,2,3,"4\n' + "".join(whole[5000:]).replace('"', "")]
    assert read(tmp_path, broken) == ["width 4999", "quote"]


def test_a_column_of_one_as_pandas_reads_it(tmp_path):
    texts = ["x\n1\n\n2\n", "x\n1\n\"\"\n2\n", "\n\nx\n5", "x\r\n1\r\n\r\n2"]
    for ours, text in zip(read(tmp_path, texts), texts):
        theirs = pd.read_csv(io.StringIO(text, newline=""))
        assert ours[0] == list(theirs.columns)
        np.testing.assert_array_equal(ours[3][:, 0], theirs["x"].to_numpy(dtype=float))


def test_floats_to_the_last_bit(tmp_path):
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2**63, size=20000, dtype=np.uint64)
    values = [x for x in bits.view(np.float64) if np.isfinite(x)]
    values += [5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.1, 1 / 3, 123456789012345678.0]
    text = "x\n" + "\n".join(repr(float(x)) for x in values) + "\n"
    ours = read(tmp_path, [text])[0]
    np.testing.assert_array_equal(ours[3][:, 0], values)


def test_other_separators_and_no_names(tmp_path):
    text = "1;a;2,5\n3;b;\n"
    ours = read(tmp_path, [text], comma=";", names=False)[0]
    assert ours[0] == []
    same(ours[1], [[1.0, "a", "2,5"], [3.0, "b", float("nan")]])
    assert ours[2] == [[], ["a", "b"], ["2,5"]]
    ours = read(tmp_path, ["1\ta b\t2\n"], comma="\t", names=False)[0]
    same(ours[1], [[1.0, "a b", 2.0]])


def test_trouble(tmp_path):
    texts = ['a,b\n1,"2\n', "a,b\n1,2\n3\n", "a,b\n1,2\n\n3,4\n5,6,7\n", '"a', "a,b\n1,2,\n"]
    assert read(tmp_path, texts) == ["quote", "width 1", "width 2", "quote", "width 0"]


def test_nothing_and_marks(tmp_path):
    ours = read(tmp_path, ["", "a,b", b"\xef\xbb\xbfa,b\n1,2\n", b"\xef\xbb", "\n\n\n"])
    assert ours[0][0] == [] and ours[0][1] == []
    assert ours[1][0] == ["a", "b"] and ours[1][1] == []
    assert ours[2][0] == ["a", "b"] and ours[2][1] == [[1.0, 2.0]]
    assert len(ours[3][0]) == 1 and ours[4][0] == []


def test_bytes_that_are_no_text(tmp_path):
    rng = np.random.default_rng(3)
    # Whatever the bytes are, it answers.
    texts = [bytes(rng.choice(list(b'a1",\n\r\xff\x80\xc3.') , size=rng.integers(0, 200)).astype(np.uint8)) for _ in range(300)]
    assert len(read(tmp_path, texts)) == 300


def test_levels_and_codes_as_pandas_makes_them(tmp_path):
    rng = np.random.default_rng(4)
    words = ["red", "Red", "re", "", "blue", "é", "zebra", "a,b", "NA", "10x"]
    for index in range(20):
        frame = pd.DataFrame({"c": rng.choice(words, size=60), "d": rng.choice(words[:4], size=60)})
        path = tmp_path / f"levels{index}.csv"
        frame.to_csv(path, index=False)
        theirs = pd.read_csv(path)
        header, rows, levels, table = read(tmp_path, [path.read_bytes()])[0]
        for j, name in enumerate(["c", "d"]):
            codes, uniques = pd.factorize(theirs[name], sort=True)
            assert levels[j] == list(uniques)
            np.testing.assert_array_equal(np.nan_to_num(table[:, j], nan=-1), codes)


# ---- Models in files

def people(count, seed):
    """A table as people keep them: numbers and texts, with holes in both."""
    rng = np.random.default_rng(seed)
    age, income = rng.normal(40, 12, count).round(1), rng.lognormal(10, 0.6, count).round(2)
    city = rng.choice(["Oslo", "Paris, FR", 'Saint "X"', "東京"], count, p=[0.4, 0.3, 0.2, 0.1])
    plan = rng.choice(["free", "basic", "pro"], count)
    visits = rng.poisson(5, count)
    noise = rng.normal(size=count)
    pull = 0.05 * (age - 40) + (income > 25000) * 1.0 + (city == "Oslo") * 1.2 - (plan == "free") * 1.5 + 0.1 * visits - 0.5
    frame = pd.DataFrame({"age": age, "city": city, "income": income, "bought": (pull + 0.7 * noise > 0).astype(int), "plan": plan, "visits": visits})
    frame["spent"] = (20 * pull + 3 * noise).round(3)
    for name in ["age", "income"]:
        frame.loc[rng.random(count) < 0.08, name] = np.nan
    return frame


def recipe(estimator, texts, numbers):
    return make_pipeline(ColumnTransformer([
        ("texts", OneHotEncoder(handle_unknown="ignore", sparse_output=False), texts),
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers)]), estimator)


def trial(tmp_path, kind, target, drops):
    frame, later = people(900, 1).drop(columns=drops), people(400, 2).drop(columns=drops)
    # A city that the model has never seen, and one that is now missing.
    later.loc[:20, "city"] = "Atlantis"
    here, there, kept = tmp_path / "learn.csv", tmp_path / "later.csv", tmp_path / "model.bin"
    frame.to_csv(here, index=False)
    later.to_csv(there, index=False)
    assert run([f"learn {kind} {here} {target} {kept}"])[0].startswith("kept")
    line = run([f"predict {kind} {there} {target} {kept}"])[0]
    return pd.read_csv(here), pd.read_csv(there), line


TEXTS, NUMBERS = ["city", "plan"], ["age", "income", "visits"]


@pytest.mark.parametrize("kind,theirs", [("ridge", Ridge(alpha=1.0)), ("elastic", ElasticNet(alpha=0.1, l1_ratio=0.5, tol=1e-12, max_iter=100000))])
def test_kept_lines(tmp_path, kind, theirs):
    frame, later, line = trial(tmp_path, kind, "spent", ["bought"])
    ours = np.array([of_word(word) for word in line.split()])
    model = recipe(theirs, TEXTS, NUMBERS).fit(frame, frame["spent"])
    np.testing.assert_allclose(ours, model.predict(later), rtol=1e-6, atol=1e-6)


def test_kept_logistic(tmp_path):
    frame, later, line = trial(tmp_path, "logistic", "bought", ["spent"])
    ours = np.array([int(word) for word in line.split()])
    model = recipe(LogisticRegression(tol=1e-10, max_iter=1000), TEXTS, NUMBERS).fit(frame, frame["bought"])
    np.testing.assert_array_equal(ours, model.predict(later))
    assert (ours == later["bought"]).mean() > 0.75


@pytest.mark.parametrize("kind,theirs", [
    ("forest", RandomForestClassifier(200, random_state=0)),
    ("boosting", HistGradientBoostingClassifier(max_depth=4, max_leaf_nodes=None, l2_regularization=1.0, early_stopping=False))])
def test_kept_trees_are_as_good(tmp_path, kind, theirs):
    frame, later, line = trial(tmp_path, kind, "bought", ["spent"])
    ours = np.array([int(word) for word in line.split()])
    model = recipe(theirs, TEXTS, NUMBERS).fit(frame, frame["bought"])
    truth = later["bought"].to_numpy()
    assert abs((ours == truth).mean() - (model.predict(later) == truth).mean()) < 0.04


def test_a_damaged_or_other_file_is_refused(tmp_path):
    trial(tmp_path, "logistic", "bought", ["spent"])
    there, kept = tmp_path / "later.csv", tmp_path / "model.bin"
    whole = kept.read_bytes()
    rng = np.random.default_rng(5)
    requests = [f"predict boosting {there} bought {kept}", f"predict forest {there} bought {kept}"]
    for index in range(200):
        damaged = bytearray(whole)
        if index % 4 == 0:
            damaged = damaged[:int(rng.integers(0, len(whole)))]
        else:
            place = int(rng.integers(0, len(whole)))
            damaged[place] ^= 1 << int(rng.integers(0, 8))
        path = tmp_path / f"damaged{index}.bin"
        path.write_bytes(damaged)
        requests.append(f"predict logistic {there} bought {path}")
    # A line has the same shape in a file, whatever made it, so only the kinds above differ.
    assert set(run(requests)) == {"refused"}
