"""Rebuild legal endpoints and charges, then pair comparisons at fixed article level."""

import sys
from functools import lru_cache

import numpy as np

from src.aspen import READERS, SAMPLES
from src.data import CACHE, squad
from src.pine_data import Book, chunks, receipt
from src.pine_score import indicators
from src.poplar import CHECK, EXTRA, FULL, MENU, PRIMARY, fees, layout
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .common import score, write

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
)
BILLS = tuple(
    pre + k for pre in ("", "padded_") for k in ("layers", "pairs", "extra", "mac", "full")
)


def load(stage, name, readers, menu):
    (log,) = receipt(name + "_" + stage + "_reads")
    p = CACHE / name / (stage + ".npz")
    check(digest(p) == log["sha256"])
    with np.load(p) as f:
        out = {k: f[k] for k in f.files}
    book = Book.load("tune" if stage == "pilot" else stage)
    data = book.data
    n = int(log["pairs"])
    check(len(readers) == int(log["readers"]) and len(menu) == int(log["plans"]))
    check(n == 32 if stage == "pilot" else n == 2048)
    check(
        int(log["n"]) * 2 == n
        and np.array_equal(data.ask[:n], out["ask"])
        and np.array_equal(data.addr[:n], out["addr"])
    )
    check(
        out["answer"].shape == (len(menu), len(readers), n, 6)
        and set(out) == {"answer", "ask", "addr", *BILLS}
    )
    return book, out


def validate(book, z, menu, baseline):
    # Baseline answers of each reader in the same order as in z.
    n = len(z["ask"])
    avail = np.zeros(z["answer"].shape[:3], bool)
    for ix in chunks(book.data.lengths[:n]):
        p = book.data.batch(ix)
        v = book.inputs(ix, p)
        paths = {}
        for j, (m, f, r) in enumerate(menu):
            if (m, f) not in paths:
                paths[m, f] = layout(p, v, m, f)
            path = paths[m, f]
            costs = fees(p, path, r, m)
            for k in BILLS:
                check(np.array_equal(z[k][j, ix], costs[k]))
            for i, full in enumerate(baseline):
                a = z["answer"][j, i, ix]
                check(
                    np.isfinite(a).all()
                    and (a[:, 0] == 0).all()
                    and (a[:, 1:3] == np.rint(a[:, 1:3])).all()
                )
                check(
                    ((a[:, 1] < a[:, 2]) & (a[:, 2] - a[:, 1] <= 30)).all()
                    and p.surviving(path.keep, a).all()
                )
                avail[j, i, ix] = p.surviving(path.keep, full[ix])
    return avail


def summarize(stage, book, z, readers, menu, baseline):
    avail = validate(book, z, menu, baseline)
    source = squad(book.data.name)
    doc = z["addr"]
    ask = z["ask"]
    n = len(doc)
    check(
        np.array_equal(ask[::2], ask[1::2])
        and np.array_equal(doc[::2], source.labels[ask[::2]])
        and (doc[1::2] != doc[::2]).all()
    )
    articles, g = np.unique(book.data.title[:n:2], return_inverse=True)
    check(len(articles) > 0 and (stage == "pilot" or len(articles) == 48))

    @lru_cache(maxsize=131072)
    def assess(i, a, b):
        src = book.data.passage
        off = src.ptr[doc[i]]
        u, v = src.slots[off + a, 0], src.slots[off + b - 1, 1]
        text = source.docs[doc[i]]
        check(0 <= u < v <= len(text))
        chosen = text[u:v].strip()
        check(chosen)
        return score(chosen, source.refs[ask[i]])

    logs, details, groups = {}, {}, []
    for i, reader in enumerate(readers):
        for j, (m, f, mode) in enumerate(menu):
            key = reader, m, f, mode
            head = dict(stage=stage, reader=reader, selector=m, rate=f, mode=mode)
            a = z["answer"][j, i]
            grades = np.array([assess(ix, int(t[1]), int(t[2])) for ix, t in enumerate(a)])
            marks = indicators(a, baseline[i], avail[j, i], doc, grades)
            notes = np.stack([np.bincount(g, weights=marks[k]) for k in METRICS], axis=1)
            totals = notes.sum(0) / (n // 2)
            check(set(marks) == set(METRICS) and np.isfinite(totals).all())
            counts = np.bincount(g)
            for pg, (size, result) in enumerate(zip(counts, notes, strict=True)):
                groups.append(
                    dict(**head, article=pg, n=int(size), **dict(zip(METRICS, result, strict=True)))
                )
            details[key] = notes
            charges = {k: int(z[k][j].sum()) for k in BILLS}
            logs[key] = dict(
                **head,
                articles=len(articles),
                n=n // 2,
                **dict(zip(METRICS, totals, strict=True)),
                **charges,
                fraction=charges["mac"] / charges["full"],
                padded_share=charges["padded_mac"] / charges["padded_full"],
            )
    return logs, details, groups, counts


def contrasts(keys, anchor):
    for k in keys:
        model, method, f, mode = k
        controls = [anchor]
        if mode != "omit":
            controls.append((*k[:3], "omit"))
        if method == "heat" and f in CHECK and mode in ("both", "omit"):
            controls.extend((model, s, f, mode) for s in EXTRA)
        for t in dict.fromkeys(controls):
            if k != t and t in keys:
                yield k, t


def compare(stage, seed, logs, details, counts, pairs, primary):
    rng = np.random.default_rng(seed)
    m = len(counts)
    w = rng.multinomial(m, [1 / m] * m, size=10000).astype(float)
    d = w @ counts
    for k, t in pairs:
        delta = details[k] - details[t]
        diff = delta.sum(0) / counts.sum()
        lo, hi = np.quantile(w @ delta / d[:, None], [0.025, 0.975], axis=0)
        yield dict(
            stage=stage,
            reader=k[0],
            selector=k[1],
            rate=k[2],
            mode=k[3],
            other=t[0],
            control=t[1],
            level=t[2],
            against=t[3],
            seed=seed,
            draws=len(w),
            primary=int((k, t) == primary),
            relative=logs[k]["mac"] / logs[t]["mac"],
            **{
                pre + j: v
                for pre, z in (("", diff), ("lo_", lo), ("hi_", hi))
                for j, v in zip(METRICS, z, strict=True)
            },
        )


def screen(logs, full):
    out = []
    for r in logs.values():
        quality = int(r["f1"] >= full["f1"] - 0.01 and r["source"] >= full["source"] - 0.01)
        out.append(
            dict(
                **r,
                quality=quality,
                under_half=int(r["fraction"] <= 0.5),
                candidate=int(quality and r["fraction"] <= 0.5),
            )
        )
    return out


def grade(stage):
    book, z = load(stage, "poplar", READERS, MENU)
    logs, info, groups, sizes = summarize(stage, book, z, READERS, MENU, z["answer"][0])
    full = ("original", *FULL)
    pairs = []
    if stage != "pilot":
        seed = 172619 + (stage == "check")
        main = (PRIMARY, (*PRIMARY[:3], "omit")) if stage == "check" else None
        pairs = list(compare(stage, seed, logs, info, sizes, contrasts(logs, full), main))
        if stage == "check":
            (r,) = [x for x in pairs if x["primary"]]
            print("primary", r["f1"], r["lo_f1"], r["hi_f1"], flush=True)
    return screen(logs, logs[full]), groups, pairs


def publish(name, stages, fn, checking):
    out = [[], [], []]
    for stage in stages:
        for i, v in enumerate(fn(stage)):
            out[i].extend(v)
    for kind, records in zip(("summary", "articles", "paired"), out, strict=True):
        target = name + "_" + kind
        if checking:
            check(receipt(target) == [{k: str(v) for k, v in row.items()} for row in records])
        else:
            write(target, records)
        print(target, len(records), flush=True)


def main(checking):
    check_seals(
        "POPLAR-PLAN",
        "POPLAR-CORE",
        "POPLAR-DEVICE",
        "POPLAR-READ-CODE",
        "POPLAR-GRADE-CODE",
        *["POPLAR-" + s.upper() for s in SAMPLES],
    )
    publish("poplar", SAMPLES, grade, checking)


if __name__ == "__main__":
    main({"verify": True, "export": False}[sys.argv[1]])
