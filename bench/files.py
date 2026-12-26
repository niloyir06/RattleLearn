"""How long it takes to read a CSV file, against pandas."""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

CLI = sys.argv[1]


def time_of(work, tries=5):
    best = None
    for _ in range(tries):
        start = time.perf_counter()
        work()
        took = time.perf_counter() - start
        best = took if best is None else min(best, took)
    return best * 1e3


def ours(path, threads):
    out = subprocess.run([CLI], input=f"time_sheet {path} {threads}\n" * 5, capture_output=True, text=True, check=True).stdout.splitlines()
    return [min(int(line.split()[i]) for line in out) / 1e6 for i in (0, 1)]


rng = np.random.default_rng(0)
with tempfile.TemporaryDirectory() as folder:
    count = 100_000
    whole = pd.DataFrame(rng.normal(size=(count, 20)), columns=[f"x{i}" for i in range(20)])
    mixed = whole.iloc[:, :8].round(3)
    mixed["city"] = rng.choice(["Oslo", "Paris, FR", "Berlin", "Lima"], count)
    mixed["count"] = rng.integers(0, 1000, count)
    for name, frame in [("numbers with all digits", whole), ("numbers with 3 digits", whole.round(3)), ("numbers and texts", mixed)]:
        path = Path(folder) / "table.csv"
        frame.to_csv(path, index=False)

        def fast():
            table = pd.read_csv(path)
            for column in table.columns[table.dtypes.map(lambda kind: kind != float and kind != int)]:
                table[column] = pd.factorize(table[column], sort=True)[0]
            table.to_numpy(dtype=float)

        times = ", ".join("%d threads %.0f ms (as numbers %.0f)" % (threads, *ours(path, threads)) for threads in (1, 4, 8))
        print(f"{name}: {path.stat().st_size / 1e6:.0f} MB, ours {times}, pandas {time_of(fast):.0f} ms")
