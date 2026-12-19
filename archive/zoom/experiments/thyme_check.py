"""Paid length controls, expectation and public replay on the prior 60 books."""

import csv
import sys

import numpy as np

from src.guten import check
from src.poppy_decision import book
from src.poppy_decision import labels as poppy_labels
from src.poppy_learn import target
from src.poppy_store import graph, inventory, read
from src.thyme import COLUMNS, FLAGS, FORMER, INPUTS, SUBJECTS, WIDTHS, evaluate, labels, plan
from src.tulip import ROOT, save
from src.velocity_store import check_seals

from .common import write
from .poppy_select import frozen

STORE = ROOT / "results" / "thyme_books.npz"
DRAWS = 10000
SEED = 2612141
N = len(SUBJECTS)


def choices():
    rows = read("choice")
    check(tuple(k["kind"] + "_" + k["goal"] for k in rows) == SUBJECTS[:-1])
    return [k["name"] for k in rows] + [FORMER]


def collect():
    check_seals(
        "POPPY-COMMITTED",
        "POPPY-TEST-TARGETS",
        "POPPY-TARGET-CODE",
        "POPPY-STORE-CODE",
        "POPPY-LEARN-CODE",
        "POPPY-SELECT-CODE",
    )
    ids, values, forced, size = [], [], [], []
    methods = choices()
    for r, p, t in zip(
        inventory("test"), read("test_placements"), read("test_targets"), strict=True
    ):
        layout, old, fields, x = graph(r)
        a = x[:, [fields.index("local__" + f) for f in INPUTS]]
        names = poppy_labels(book(old))
        selected = frozen(r, p, names)[:, [names.index(k) for k in methods]]
        pending = []
        for i, edges in enumerate(layout.links()):
            loc = layout.ptr[i * 3 : i * 3 + 4]
            groups = [slice(s, t) for s, t in zip(loc, loc[1:], strict=False)]
            rates, total = plan([a[g] for g in groups], selected[i], edges)
            check(total[-1] == edges[0].sum(0) @ edges[1].sum(1))
            pending.append((rates, total, groups))
        y = target(r, t)
        check(np.array_equal(a[:, 0], y[:, 5]))
        v = []
        u = []
        count = 0
        for i, (rates, total, groups) in enumerate(pending):
            out, stats = evaluate(rates, total, [y[g] for g in groups], selected[i])
            v.append(out)
            u.append(stats)
            count += total[-1]
        ids.append(int(r["book"]))
        values.append(np.sum(v, axis=0))
        forced.append(np.sum(u, axis=0))
        size.append(count)
        if len(ids) % 10 == 0:
            print("verified", len(ids))
    data = dict(
        books=ids,
        values=values,
        stats=forced,
        paths=size,
        names=labels(),
        columns=COLUMNS,
        stats_names=FLAGS,
        attribution=methods,
    )
    print("verified", sum(size), save(STORE, data))


def load():
    with np.load(STORE) as z:
        books = z["books"]
        v = z["values"]
        stats = z["stats"]
        check(z["names"].tolist() == list(labels()) and z["columns"].tolist() == list(COLUMNS))
        check(z["stats_names"].tolist() == list(FLAGS) and z["attribution"].tolist() == choices())
        check(
            (z["paths"] >= 30).all()
            and v.shape == (60, len(labels()), 3, 5)
            and stats.shape == (60, N, 3, len(FLAGS))
        )
    with np.load(ROOT / "results" / "poppy_test_books.npz") as z:
        check(np.array_equal(z["books"], books))
        old = z["values"][:, [z["names"].tolist().index(k) for k in choices()]]
        check(np.allclose(old[:, :, :, [0, 1, 2, 5, 6]], v[:, :N]))
    check(
        np.allclose(v[:, :N, :, 3], v[:, N : 2 * N, :, 3])
        and np.allclose(v[:, :N, :, 3], v[:, 2 * N : 3 * N, :, 3])
    )
    check((stats[..., 1] <= stats[..., 2]).all() and (stats[..., 2] <= stats[..., 3]).all())
    check((stats[..., 4] + 1e-10 >= stats[..., 5]).all())
    return v, stats


def paired(values):
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(60, np.full(60, 1 / 60), size=DRAWS)
    full = np.vstack([np.ones(60), draws])
    z = values[..., :3] * 100 / 1800
    z = np.concatenate((z, z.mean(2, keepdims=True)), axis=2)
    scored = (full @ z.reshape(60, -1)).reshape(-1, len(labels()), 4, 3)
    start = N * 3 + 1
    simple = np.arange(start, len(labels()) - 8)
    best = np.arange(start, len(labels()))
    out = []
    for group, idx in [
        ("length", simple),
        ("diversity", best),
        ("nested_length", simple[::2]),
        ("nested_diversity", best[::2]),
        ("paired", None),
        ("independent", None),
        ("uniform", None),
    ]:
        if idx is not None:
            v = scored[:, idx].max(1)
            top = idx[scored[0, idx].argmax(0)]
        for i, key in enumerate(SUBJECTS):
            if idx is None:
                j = dict(paired=N + i, independent=N * 2 + i, uniform=N * 3)[group]
                top = np.full((4, 3), j)
                v = scored[:, j]
            delta = scored[:, i] - v
            q = np.quantile(delta[1:], [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4], axis=0)
            for h, width in enumerate((*WIDTHS, "mean")):
                for m, metric in enumerate(COLUMNS[:3]):
                    a, b, c, d = q[:, h, m]
                    out.append(
                        dict(
                            subject=key,
                            against=group,
                            controls=len(idx) if idx is not None else 1,
                            width=width,
                            metric=metric,
                            n=1800,
                            best=labels()[top[h, m]],
                            mine=scored[0, i, h, m],
                            rival=v[0, h, m],
                            delta=delta[0, h, m],
                            lo=a,
                            hi=b,
                            sim_lo=c,
                            sim_hi=d,
                            draws=DRAWS,
                            seed=SEED,
                        )
                    )
    return out


def run(action):
    check(action in ("export", "verify", "report", "replay"))
    check_seals("THYME-PLAN", "THYME-CODE", "POPPY-GRADED", "POPPY-SELECTED", "POPPY-DECISION-CODE")
    if action in ("export", "verify"):
        collect()
    else:
        check_seals("THYME-BOOKS")
    v, s = load()
    if action in ("export", "verify"):
        return
    summary = [
        dict(label=k, width=w, n=1800, **dict(zip(COLUMNS, z, strict=True)))
        for k, b in zip(labels(), v.sum(0), strict=True)
        for w, z in zip(WIDTHS, b, strict=True)
    ]
    forced = [
        dict(subject=k, width=w, n=1800, **dict(zip(FLAGS, z, strict=True)))
        for k, b in zip(SUBJECTS, s.sum(0), strict=True)
        for w, z in zip(WIDTHS, b, strict=True)
    ]
    for name, rows in [("summary", summary), ("forced", forced), ("paired", paired(v))]:
        stem = "thyme_" + name
        if action == "report":
            write(stem, rows)
        with (ROOT / "results" / (stem + ".csv")).open() as f:
            for a, b in zip(rows, csv.DictReader(f), strict=True):
                check(a.keys() == b.keys())
                for k, x in a.items():
                    if str(x) != b[k]:
                        check(np.isclose(float(x), float(b[k]), rtol=1e-10, atol=1e-9))
        print("verified", action, stem, len(rows))


if __name__ == "__main__":
    run(sys.argv[1])
