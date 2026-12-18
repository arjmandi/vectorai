"""Commit every display and focus. No training labels, old answers or evaluation grades."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.marigold import CONDITIONS
from src.marigold_features import Source, features
from src.marigold_focus import OPTIONS, Layout
from src.marigold_menu import FAMILIES, paths, quotation
from src.marigold_model import Model
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import tokens, write
from .marigold_fit import BASE, file
from .marigold_inputs import NAMES, cases, enroll, ledger
from .tulip_fit import sources
from .tulip_predict import fetch


def output(book):
    return BASE / (str(book) + "-choice.npz")


def models():
    rows = ledger("marigold_fit")
    check([v["model"] for v in rows] == list(CONDITIONS))
    for row in rows:
        f = file(row["model"])
        check(digest(f) == row["sha"])
        yield Model.open(f)


def one(data, trace, options, proposals, machines):
    m, _, _, _, _, questions, shelf, guard, *_ = data
    source = Source.make(shelf, tokens)
    curves = trace.expose(2)
    rows = [features(source, data, curves, j, tokens(q), j == 0) for j, q in enumerate(questions)]
    check(all(r.names == rows[0].names for r in rows))
    x = np.vstack([r.x for r in rows])
    ix = np.cumsum([0] + [len(r.x) for r in rows])
    rank = np.concatenate([r.ranks for r in rows])
    forecasts = []
    begin = clock()
    for model in machines:
        forecasts.append(model.estimate(x, rows[0].names, rank))
    estimate = clock() - begin
    fixed = []
    dynamic = []
    all_loc = []
    dims = []
    audit = np.zeros((len(CONDITIONS), 3, 3), "d")
    tried = sizes = 0
    peak = 0.0
    for j, ((g, base), r, (spans, mass)) in enumerate(zip(options, rows, proposals, strict=True)):
        layout = Layout.make(g, shelf.ptr, guard, source, r)
        limits = []
        expected = []
        work = None
        for k, (p, h) in enumerate(forecasts):
            sl = slice(ix[j], ix[j + 1])
            loc, z, count, cap = layout.solve(r.ranks, p[sl], h[sl])
            layout.audit(loc)
            peak = max(peak, cap)
            if work is None:
                work = count
            check(work == count)
            sizes = max(sizes, layout.size)
            changed = np.any(loc[:, :3] != loc[:, 3:6], axis=2)
            audit[k, :, 0] += len(loc)
            audit[k, :, 1] += changed.sum(0)
            audit[k, :, 2] = np.maximum(audit[k, :, 2], np.abs(z[:, :3] - z[:, 3:6]).max(0))
            limits.append(loc)
            expected.append(z)
        tried += work
        fixed.append(base)
        dynamic.append(paths(g, np.column_stack(expected), spans, mass))
        all_loc.append(np.concatenate(limits, axis=1))
        dims.append(g.widths)
    record = dict(
        fixed=np.array(fixed, "i2"),
        routes=np.array(dynamic, "i2"),
        loc=np.vstack(all_loc),
        sizes=np.array(dims, "i2"),
        models=np.array(CONDITIONS),
        terms=np.array(OPTIONS),
        names=np.array(NAMES),
        audit=audit,
    )
    check(record["loc"].shape == (record["sizes"].sum(), FAMILIES, 2))
    t = dict(
        book=m["book"],
        input=m["input"],
        nodes=len(record["loc"]),
        intervals=tried,
        events=len(x),
        max_size=sizes,
        max_relative=peak,
        estimate=estimate,
    )
    return record, t


def run(split, action):
    check(action in ("export", "verify") and split in ("val", "test"))
    check_seals(
        "MARIGOLD-PLAN",
        "MARIGOLD-CORE",
        "MARIGOLD-FIT-CODE",
        "MARIGOLD-FITTED",
        "MARIGOLD-DECISION-PLAN",
        "MARIGOLD-CHOOSE-CODE",
        "MARIGOLD-FOCUS",
        "MARIGOLD-INPUT-CODE",
        "TULIP-FORECAST-CODE",
        "TULIP-" + split.upper() + "-SPANS",
    )
    if split == "test":
        check_seals("MARIGOLD-SELECTED")
    manifest = enroll(split)
    list_span = ledger("tulip_" + split + "_spans")
    matches = list(models())
    grades = []
    all_checks = []
    start = clock()
    for j, ((d, s, t), page, probes) in enumerate(
        zip(sources(split), manifest, list_span, strict=True)
    ):
        m = d[0]
        record = cases(m, j, page)
        source = quotation(fetch(m, probes))
        z, stats = one(d, s, record, source, matches)
        f = output(m["book"])
        if action == "verify":
            check(f.exists())
        sha = save(f, z)
        grades.append(
            dict(
                split=split,
                **stats,
                observations=t["sha"],
                forecast=probes["sha"],
                elapsed=clock() - start,
                bytes=f.stat().st_size,
                sha=sha,
            )
        )
        for mode, checklist in zip(CONDITIONS, z["audit"], strict=True):
            for goal, (n, changed, gap) in zip(OPTIONS[:3], checklist, strict=True):
                all_checks.append(
                    dict(
                        split=split,
                        book=m["book"],
                        model=mode,
                        score=goal,
                        views=int(n),
                        changed=int(changed),
                        maximum=gap,
                    )
                )
        print(
            j + 1,
            m["book"],
            stats["nodes"],
            stats["intervals"],
            stats["max_size"],
            round(clock() - start, 3),
            flush=True,
        )
        start = clock()
    for name, panel in (("choices", grades), ("precision", all_checks)):
        tag = "marigold_" + split + "_" + name
        if action == "export":
            check(not (RESULTS / (tag + ".csv")).exists())
            write(tag, panel)
        else:
            for a, b in zip(panel, ledger(tag), strict=True):
                check(all(str(t) == b[k] for k, t in a.items() if k not in ("estimate", "elapsed")))
    print("verified", split, action, len(grades))


if __name__ == "__main__":
    run(*sys.argv[1:])
