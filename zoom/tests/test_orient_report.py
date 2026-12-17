import numpy as np
import pytest

from experiments.orient_build import KINDS, pack
from experiments.orient_read import POINTS, REPEATS, detail, request
from experiments.orient_report import by, clock_summary, compare_methods, draws, frontier, profiles
from src.orient import DIM, Source, normalize


def csv_rows(rows):
    return [{k: str(v) for k, v in x.items()} for x in rows]


def test_study():
    random = np.random.default_rng(349)
    parts = []
    runs = []
    levels = []
    price = []
    meta = []
    storage = {}
    for bid, n in (("308", 2), ("788", 4)):
        book = [
            Source(
                normalize(0.5 + random.normal(size=(7, DIM))),
                np.arange(1, 8),
                random.uniform(-3, 3, 7),
            )
            for _ in range(n)
        ]
        ix = [(j, k) for j in range(n) for k in range(j + 1)]
        t = np.array([request("val", bid, j, k) for j, k in ix])
        z = normalize(random.normal(size=(len(t), DIM)))
        tables = {name: pack(book, name) for name in KINDS}
        meta.append(dict(book=bid, requests=str(len(t)), seconds=0.1, setup=0.01))
        for name, data in tables.items():
            storage[bid, name] = dict(
                n=n, bytes=data.nbytes, source_bytes=556, compile=1.0, save=0.2, reopen=0.1
            )
        rows, views, ages, times = detail("val", bid, book, ix, t, z, tables)
        parts.extend(csv_rows(rows))
        runs.extend(csv_rows(views))
        levels.extend(csv_rows(ages))
        price.extend(csv_rows(times))
    count = draws([2], n=100, seed=65)
    a = by(parts, "method")
    b = compare_methods("val", meta, storage, a, count)
    trial = b["summary"][0]
    primary = a["adaptive"]
    assert trial["n"] == 13 and trial["false"] == 0 and trial["chapters"] == 6
    assert b["summary"][1]["fraction"] == 1
    assert len(profiles("val", runs, primary, ["308", "788"], count)) == len(POINTS)
    f = frontier("val", levels, primary)
    assert f[-1]["active"] == trial["reads"]
    assert f[-1]["certified"] == trial["certified"]
    assert clock_summary("val", price, meta)[0]["rounds"] == REPEATS
    with pytest.raises(ValueError):
        frontier("val", levels[:-1], primary)
    with pytest.raises(ValueError):
        clock_summary("val", price[1:], meta)
    a["adaptive"][0]["setting"] = "-1"
    with pytest.raises(ValueError):
        compare_methods("val", meta, storage, a, count)
