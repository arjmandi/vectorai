"""Grade only after all request timings and ranked addresses have been sealed."""

import sys

import numpy as np

from src.edge_data import digest
from src.fans_menu import CONTIGUOUS, POOLED, parse
from src.gauge import K
from src.gauge_grade import hit
from src.last_grade import complete
from src.shelves_grade import resamples
from src.shelves_grade import titles as grouped
from src.vertex_data import TOTAL, titles
from src.vertex_score import indices
from src.vertex_study import verify

from .fans_clock import CONTENDERS, DIRECT, PACKED, RUNS, file
from .fans_train import previous_ranks, read, save
from .hop_eval import Evidence
from .volume_data import full, gold

DRAWS = 20000
SEED = 78212


def grade(b, record, names):
    f = file(b)
    if record["sha256"] != digest(f):
        raise ValueError("Frozen replies changed")
    archive, ref = previous_ranks("test", b)
    meta = Evidence(full(b), gold(b))
    truth = archive[DIRECT]
    original = complete(truth, meta)[:, 0]
    with np.load(f, allow_pickle=False) as t:
        if tuple(t["keys"]) != names or t["ids"].shape != (RUNS, meta.n, len(names), K):
            raise ValueError("Unexpected group")
        every = {k: t[k] for k in ("ids", "score", "ns", "width", "gap", "bought", "work")}
    if any(not np.array_equal(v[0], v[1]) for k, v in every.items() if k != "ns"):
        raise ValueError("Disagreement on repeated calls")
    output = {}
    audit = []
    for j, name in enumerate(names):
        ids = every["ids"][0, :, j]
        if name in (DIRECT, *PACKED) and not np.array_equal(ids, archive[name]):
            raise ValueError("Changed direct or external ranks")
        scores = every["score"][0, :, j]
        exact = (ids == truth).all(axis=1)
        if name not in PACKED:
            common = ids[:, :, None] == truth[:, None, :]
            error = np.abs(scores[:, :, None] - ref[:, None, :])[common]
            peak = error.max(initial=0.0)
            if (name == DIRECT or name not in CONTENDERS) and peak > 2.0e-6:
                raise ArithmeticError("Unexpected direct score variation")
        else:
            peak = -1.0
        audit.append(dict(book=b, method=name, exact=int(exact.sum()), observed=meta.n, peak=peak))
        quality = complete(ids, meta)
        output[name] = dict(
            exact=exact,
            overlap=hit(ids, truth).mean(1),
            same=hit(ids, truth).all(1),
            first=ids[:, 0] == truth[:, 0],
            complete=quality[:, 0],
            words=quality[:, 2],
            any3=complete(ids[:, :3], meta)[:, 1],
            gained=quality[:, 0] > original,
            lost=quality[:, 0] < original,
            width=every["width"][0, :, j],
            gap=every["gap"][0, :, j],
            bought=every["bought"][0, :, j],
            work=every["work"][0, :, j],
            ms=every["ns"][:, :, j].mean(0) * 1.0e-6,
        )
    return output, audit, meta.hops


def assemble():
    rows = read("test_records")
    if (
        tuple(int(r["book"]) for r in rows) != titles("test")
        or tuple(sum(int(r[k]) for r in rows) for k in ("n", "groups", "positions"))
        != TOTAL["test"]
    ):
        raise ValueError("Different cohort")
    totals = read("test_totals")
    names = tuple(r["method"] for r in totals)
    books = []
    hops = []
    audit = []
    parts = []
    for r in rows:
        b = int(r["book"])
        panel, diagnostic, h = grade(b, r, names)
        books.append(np.full(len(h), b))
        hops.append(h)
        audit.extend(diagnostic)
        parts.append(panel)
    combined = {
        name: {k: np.concatenate([p[name][k] for p in parts]) for k in parts[0][name]}
        for name in names
    }
    for r in totals:
        v = combined[r["method"]]
        for k in ("exact", "overlap", "first", "width"):
            if not np.isclose(v[k].mean(), float(r[k]), rtol=0.0, atol=1.0e-12):
                raise ValueError("Replicated scores disagree")
        if not np.isclose(v["ms"].sum() / 1000, float(r["seconds"]), rtol=0.0, atol=1.0e-8):
            raise ValueError("Replicated costs disagree")
    return combined, np.concatenate(books), np.concatenate(hops), audit


def family(name):
    if name in CONTENDERS:
        return name
    rule = parse(name).rule
    if rule.kind in CONTIGUOUS:
        return "contiguous"
    if rule.kind in POOLED:
        return "grouped"
    return rule.kind


def summarize(panel, books, hops):
    output = []
    choices = read("val_choices")
    for group, mask in [
        ("all", np.ones(len(hops), bool)),
        ("four", hops == 4),
        ("other", hops != 4),
    ]:
        idx, sizes = indices(books, mask)
        baseline = panel[DIRECT]
        for name, v in panel.items():
            direct = baseline["complete"][idx].mean()
            quality = v["complete"][idx].mean()
            sufficient = (
                v["exact"][idx].mean() >= 0.95
                and v["overlap"][idx].mean() >= 0.99
                and quality >= direct - 0.01
            )
            means = {k: d[idx].mean() for k, d in v.items()}
            counters = {
                f"n_{k}": int(v[k][idx].sum())
                for k in ("exact", "same", "complete", "first", "any3", "gained", "lost")
            }
            stats = {
                f"work_{k}": grouped(v[k][idx], sizes).mean()
                for k in ("complete", "exact", "overlap")
            }
            output.append(
                dict(
                    group=group,
                    method=name,
                    family=family(name),
                    choice="|".join(z["group"] for z in choices if z["method"] == name),
                    n=len(idx),
                    works=len(sizes),
                    sufficient=int(sufficient),
                    seconds=v["ms"][idx].sum() / 1000,
                    p50=np.median(v["ms"][idx]),
                    p95=np.quantile(v["ms"][idx], 0.95),
                    **means,
                    **counters,
                    **stats,
                )
            )
    return output


def intervals(panel, books, selection, draws=DRAWS):
    idx, sizes = indices(books, np.ones(len(books), bool))
    primary = selection["primary"]
    methods = (selection["full"], selection["contiguous"], DIRECT)
    data = panel[primary]
    good = panel[DIRECT]
    columns = [
        data["exact"],
        data["overlap"],
        data["complete"].astype(float) - good["complete"],
        data["ms"],
        *(panel[t]["ms"] for t in methods),
    ]
    raw = np.column_stack(columns)[idx].astype(float)
    inputs = grouped(raw, sizes)
    rng = np.random.default_rng(SEED)
    values = resamples(rng, "title", sizes, draws) @ inputs
    center = inputs.mean(axis=0)
    if np.min(values[:, 3]) <= 0:
        raise ValueError("Zero cost in bootstrap")
    order = (
        ("exact", ""),
        ("overlap", ""),
        ("complete_change", DIRECT),
        *(("speed", k) for k in methods),
    )
    result = []
    for i, (metric, other) in enumerate(order):
        if i < 3:
            est = center[i]
            sample = values[:, i]
        else:
            est = center[i + 1] / center[3]
            sample = values[:, i + 1] / values[:, 3]
        tail = 0.025 / len(order)
        low, high, lower, upper = np.quantile(sample, (0.025, 0.975, tail, 1 - tail))
        result.append(
            dict(
                metric=metric,
                policy=primary,
                reference=other,
                estimate=est,
                lo=low,
                hi=high,
                lower=lower,
                upper=upper,
                draws=draws,
                comparisons=len(order),
                works=len(sizes),
                seed=SEED,
            )
        )
    return result


def main():
    for k in ("FANS", "FANS-MENU", "FANS-CHOICES", "FANS-REPLIES", "FANS-GRADE"):
        verify(k + ".sha256")
    panel, books, hops, audit = assemble()
    selection = {v["group"]: v["method"] for v in read("val_choices")}
    outcomes = summarize(panel, books, hops)
    effects = intervals(panel, books, selection)
    save("test_outcomes", outcomes)
    save("test_audit", audit)
    save("test_effects", effects)
    for r in outcomes:
        if r["group"] == "all":
            print(
                r["method"], r["n_exact"], r["n_complete"], round(r["seconds"], 4), r["sufficient"]
            )


if __name__ == "__main__":
    if sys.argv[1:] != ["test"]:
        raise ValueError("Missing test stage")
    main()
