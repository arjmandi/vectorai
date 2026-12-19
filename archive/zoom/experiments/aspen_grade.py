"""Reconstruct selected words only after fixing all numerical predictions."""

import sys
from functools import lru_cache

import numpy as np

from src.aspen import MENU, MODES, READERS, SELECTION, Layouts, bill
from src.data import CACHE, squad
from src.pine_data import Book, chunks, receipt
from src.pine_score import indicators
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .common import score, write

KEYS = (
    "layers",
    "pairs",
    "keys",
    "mac",
    "padded_layers",
    "padded_pairs",
    "padded_keys",
    "padded_mac",
    "cache_layers",
)
METRICS = (
    "source",
    "f1",
    "em",
    "given",
    "grounded",
    "matches",
    "lost",
    "changes",
    "source_match",
    "rival_match",
    "source_missing",
    "rival_missing",
    "restricted_match",
    "restricted_score",
    "exact_logits",
    "mean_difference",
)


def load(stage):
    (log,) = receipt("aspen_" + stage + "_reads")
    p = CACHE / "aspen" / (stage + ".npz")
    check(digest(p) == log["sha256"])
    with np.load(p) as a:
        z = {k: a[k] for k in a.files}
    book = Book.load("tune" if stage == "pilot" else stage)
    n = len(z["ask"])
    check(
        n == int(log["pairs"]) == 2 * int(log["questions"])
        and z["answer"].shape == (len(READERS), len(MENU), n, 6)
        and np.array_equal(z["ask"], book.data.ask[:n])
        and np.array_equal(z["addr"], book.data.addr[:n])
    )
    check(np.isfinite(z["answer"]).all() and (z["maximum"] >= z["mean"]).all())
    for ix in chunks(book.data.lengths[:n]):
        p = book.data.batch(ix)
        forecast = book.inputs(ix, p)
        paths = {(m, f): Layouts.make(p, forecast, m, f) for m, f in SELECTION}
        for j, (m, f, name) in enumerate(MENU):
            path = paths.get((m, f))
            allowed = p.doc if path is None else path.layout.keep
            b = bill(p, path, MODES[name])
            check(set(b) == set(KEYS))
            for i in range(len(READERS)):
                full = z["answer"][i, 0, ix]
                v = z["answer"][i, j, ix]
                check(
                    np.all(v[:, 0] == 0)
                    and np.all(v[:, 1:3] == np.rint(v[:, 1:3]))
                    and np.all((v[:, 2] > v[:, 1]) & (v[:, 2] - v[:, 1] <= 30))
                    and p.surviving(allowed, v).all()
                    and np.array_equal(p.surviving(allowed, full), z["available"][i, j, ix])
                )
                for k, x in b.items():
                    check(np.array_equal(z[k][i, j, ix], x))
    return z, book


def grade(stage):
    z, book = load(stage)
    ask = z["ask"]
    n = len(ask)
    doc = z["addr"]
    data = book.data
    source = squad(data.name)
    check(
        np.array_equal(ask[::2], ask[1::2])
        and np.array_equal(doc[::2], source.labels[ask[::2]])
        and (doc[1::2] != doc[::2]).all()
    )
    labels, article = np.unique(data.title[:n:2], return_inverse=True)
    check(len(labels) > 0 and (stage == "pilot" or len(labels) == 48))

    @lru_cache(maxsize=131072)
    def assess(i, a, b):
        off = data.passage.ptr[doc[i]]
        u = data.passage.slots[off + a, 0]
        v = data.passage.slots[off + b - 1, 1]
        text = source.docs[doc[i]]
        check(0 <= u < v <= len(text))
        chosen = text[u:v].strip()
        check(chosen)
        return score(chosen, source.refs[ask[i]])

    logs = []
    groups = []
    for i, reader in enumerate(READERS):
        reference = z["answer"][i, 0]
        for j, (m, f, name) in enumerate(MENU):
            header = dict(stage=stage, reader=reader, selector=m, rate=f, mode=name)
            answer = z["answer"][i, j]
            restricted = z["answer"][i, MENU.index((m, f, "masked")) if j else 0]
            grades = np.array([assess(k, int(a), int(b)) for k, (_, a, b, *_) in enumerate(answer)])
            y = indicators(answer, reference, z["available"][i, j], doc, grades)
            same = (answer[:, 1:3] == restricted[:, 1:3]).all(1)
            y.update(
                restricted_match=same.reshape(-1, 2).mean(1),
                restricted_score=(answer == restricted).all(1).reshape(-1, 2).mean(1),
                exact_logits=(z["maximum"][i, j] == 0).reshape(-1, 2).mean(1),
                mean_difference=z["mean"][i, j].reshape(-1, 2).mean(1),
            )
            check(set(y) == set(METRICS))
            rates = {k: np.bincount(article, weights=y[k]) for k in METRICS}
            c = np.bincount(article)
            for pair, q in enumerate(c):
                groups.append(
                    dict(**header, article=pair, n=int(q), **{k: r[pair] for k, r in rates.items()})
                )
            logs.append(
                dict(
                    **header,
                    articles=len(labels),
                    n=n // 2,
                    **{k: r.sum() / (n // 2) for k, r in rates.items()},
                    peak_difference=float(z["maximum"][i, j].max()),
                    **{k: int(z[k][i, j].sum()) for k in KEYS},
                )
            )
    return logs, groups


def main(checking):
    check_seals(
        "ASPEN-PLAN",
        "ASPEN-CORE",
        "ASPEN-DEVICE",
        "ASPEN-READ-CODE",
        "ASPEN-GRADE-CODE",
        "ASPEN-PILOT",
        "ASPEN-TUNE",
        "ASPEN-CHECK",
    )
    scores = []
    groups = []
    for stage in ("pilot", "tune", "check"):
        a, b = grade(stage)
        scores.extend(a)
        groups.extend(b)
        print(stage, len(a), len(b), flush=True)
    for k, data in (("aspen_scores", scores), ("aspen_articles", groups)):
        if checking:
            check(receipt(k) == [{j: str(v) for j, v in r.items()} for r in data])
        else:
            write(k, data)


if __name__ == "__main__":
    main({"export": False, "verify": True}[sys.argv[1]])
