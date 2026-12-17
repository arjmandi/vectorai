"""Consult SQuAD references only after sealing all selected source intervals."""

import csv
import io
import sys
from functools import lru_cache

import numpy as np

from src.data import RESULTS, squad
from src.pine import MAIN, Layout
from src.pine_data import Book, chunks, receipt, shipment
from src.pine_score import NAMES, contrast, groups, indicators
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .common import score
from .pine_read import plans, positions


def restore(pilot):
    file = shipment(pilot)
    (row,) = receipt("pine_tiny" if pilot else "pine_read")
    check(digest(file) == row["sha256"])
    book = Book.load("tune" if pilot else "check")
    n = 32 if pilot else len(book.data.ask)
    with np.load(file) as f:
        saved = {k: f[k] for k in f.files}
    check(
        np.array_equal(saved["ask"], book.data.ask[:n])
        and np.array_equal(saved["addr"], book.data.addr[:n])
        and saved["answer"].shape == (len(plans()), 2, n, 6)
        and int(row["decisions"]) == 2 * len(plans()) * n
    )
    data = book.data
    for ix in chunks(data.lengths[:n]):
        pack = data.batch(ix)
        forecast = book.inputs(ix, pack)
        main = {}
        teacher = saved["answer"][0, 0, ix]
        for j, (m, f) in enumerate(plans()):
            cost = positions(m, f, forecast, pack.length)
            layout = Layout.make(pack, cost)
            if m == MAIN:
                main[f] = cost
            changed = np.any(main[f] != cost, axis=1) if m == "nested" else np.zeros(len(ix), bool)
            check(
                np.array_equal(saved["repair"][j, ix], changed)
                and np.array_equal(saved["possible"][j, ix], pack.surviving(layout.keep, teacher))
            )
            for key, vector in layout.bill().items():
                check(np.array_equal(saved[key][j, ix], vector))
            for reader in (0, 1):
                y = saved["answer"][j, reader, ix]
                check(
                    np.all(pack.surviving(layout.keep, y))
                    and (y[:, 0] == 0).all()
                    and np.all(y[:, 1:3] == np.rint(y[:, 1:3]))
                    and (y[:, 2] - y[:, 1] <= 30).all()
                )
    return book, saved


def outcomes(book, saved):
    data = book.data
    src = squad(data.name)
    ask = saved["ask"]
    docs = saved["addr"]
    check(
        np.array_equal(ask[::2], ask[1::2])
        and np.array_equal(src.labels[ask[::2]], docs[::2])
        and (docs[::2] != docs[1::2]).all()
    )

    @lru_cache(maxsize=None)
    def quote(i, a, b):
        doc = int(docs[i])
        start = data.passage.ptr[doc]
        left = data.passage.slots[start + a, 0]
        right = data.passage.slots[start + b - 1, 1]
        text = src.docs[doc]
        check(0 <= left < right <= len(text))
        answer = text[left:right].strip()
        check(bool(answer))
        return score(answer, src.refs[ask[i]])

    pairs = len(ask)
    samples = {}
    rows = []
    for j, (method, rate) in enumerate(plans()):
        for layer, reader in enumerate(NAMES):
            answer = saved["answer"][j, layer]
            metrics = np.array([quote(i, int(a), int(b)) for i, (_, a, b, *_) in enumerate(answer)])
            y = indicators(answer, saved["answer"][0, 0], saved["possible"][j], docs, metrics)
            check(np.allclose(y["matches"] + y["lost"] + y["changes"], 1.0))
            samples[reader, method, rate] = y
            budget = {
                k: int(saved[k][j].sum())
                for k in (
                    "first",
                    "last",
                    "token_layers",
                    "attention_pairs",
                    "padded_layers",
                    "padded_pairs",
                    "repair",
                )
            }
            rows.append(
                dict(
                    reader=reader,
                    method=method,
                    rate=rate,
                    n=pairs // 2,
                    pairs=pairs,
                    **{k: float(v.mean()) for k, v in y.items()},
                    **budget,
                    work=budget["token_layers"] / rows[0]["token_layers"] if rows else 1.0,
                    padded=budget["padded_layers"] / rows[0]["padded_layers"] if rows else 1.0,
                )
            )
    return rows, samples, data.title[:pairs:2]


def store(k, rows, verify):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    file = RESULTS / f"pine_{k}.csv"
    payload = f.getvalue().encode()
    if verify:
        check(file.read_bytes() == payload)
    else:
        file.write_bytes(payload)


def run(phase):
    pilot = phase == "pilot"
    check(phase in ("export", "verify", "pilot"))
    check_seals(
        "OAK-CORE",
        "PINE-PLAN",
        "PINE-CORE",
        "PINE-READER",
        "PINE-DATA",
        "PINE-READ-CODE",
        "PINE-GRADE-CODE",
        "PINE-TINY" if pilot else "PINE-READ",
    )
    book, saved = restore(pilot)
    rows, samples, title = outcomes(book, saved)
    diffs = list(contrast(samples, title, 100 if pilot else 10_000))
    check(sum(v["primary"] for v in diffs) == 4)
    if not pilot:
        store("summary", rows, phase == "verify")
        store("articles", list(groups(samples, title)), phase == "verify")
        store("differences", diffs, phase == "verify")
        for r in diffs:
            if r["primary"]:
                print(r, flush=True)
    print("verified", len(rows), len(diffs), len(title), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
