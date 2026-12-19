"""Portable comparisons of trained memories, retaining failed deployment formats."""

import csv
import io
import sys
from collections import Counter, defaultdict

import numpy as np

from src.data import RESULTS
from src.matching_read import CONTROLS, PROBES
from src.matching_release import check
from src.matching_score import (
    MIXES,
    aggregate,
    champions,
    draws,
    effect,
    errors,
    joined,
    lines,
    menus,
)
from src.rays_score import decision, metrics
from src.velocity_store import check_seals


def rows(k):
    with (RESULTS / f"{k}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(k, records, mode):
    f = RESULTS / f"matching_{k}.csv"
    check(records and all(list(r) == list(records[0]) for r in records))
    s = io.StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    data = s.getvalue().encode()
    if mode == "export" and not f.exists():
        with f.open("xb") as out:
            out.write(data)
    if mode == "replay":
        saved = rows("matching_" + k)
        calculated = list(csv.DictReader(io.StringIO(s.getvalue())))
        for a, b in zip(saved, calculated, strict=True):
            check(list(a) == list(b))
            for name in a:
                if a[name] != b[name]:
                    check(
                        np.isclose(float(a[name]), float(b[name]), rtol=3.0e-9, atol=5.0e-9),
                        k,
                        name,
                        a[name],
                        b[name],
                    )
    else:
        check(f.read_bytes() == data, k)


def setup():
    with (
        np.load(RESULTS / "rays_panels.npz", allow_pickle=False) as base,
        np.load(RESULTS / "matching_panels.npz", allow_pickle=False) as more,
    ):
        panel = joined(base, more)
        controls = {
            k.removesuffix("_control"): base[k] for k in base.files if k.endswith("_control")
        }
    training = defaultdict(set)
    bills = defaultdict(set)
    for r in rows("rays_winners"):
        training[r["rule"]].add(int(r["field"]))
    for r in rows("rays_size"):
        bills[r["rule"]].add(int(r["total"]))
    pools = menus(panel.methods, training, bills)
    check(int(panel.lengths.sum()) == 10912 and len(panel.owner) == 406)
    finite = {r["record"] for r in rows("matching_inventory") if int(r["complete"])}
    check(finite == set(panel.methods) - set(training) | set(CONTROLS))
    return panel, pools, controls


def measurements(panel, pools, controls):
    outputs, sources = [], []
    for j, t in enumerate(PROBES):
        expected = panel.mass[j, -1].argmax(axis=1)
        for i, k in enumerate(panel.methods):
            kind = next(
                g
                for g in ("derivative", "values", "rms_all", "surgeon_all", "direct")
                if i in pools[g]
            )
            out = metrics(panel.totals[j, i].sum(axis=0))
            outputs.append(
                dict(
                    record=k,
                    strength=t,
                    group=kind,
                    strict_bytes=int(k != "direct"),
                    fixed_external=int(i in pools["published"]),
                    **out,
                )
            )
        for i, k in enumerate((*panel.methods, "original")):
            sources.append(
                dict(record=k, strength=t, **decision(panel.mass[j, i], panel.owner, expected))
            )
    for k, data in controls.items():
        sources.append(dict(record=k, strength="", **decision(data, panel.owner)))
    check(sum(r["correct"] for r in sources if r["record"] == "original") == 154)
    return outputs, sources


def intervals(panel, pools):
    effects = []
    pairs = [
        ("derivative", "all_direct"),
        ("derivative", "values"),
        ("derivative", "competitors"),
        ("derivative", "published"),
        ("field256", "all_direct"),
    ]
    extra = [
        ("field256", "direct"),
        ("field256", "direct256"),
        ("field256", "ordinary256"),
        ("field256", "published"),
        ("field256", "competitors"),
        ("derivative", "rms_all"),
        ("derivative", "surgeon_all"),
        ("fixed_slope256", "fixed_ordinary256"),
        ("values", "competitors"),
        ("fixed_slope256", "direct256"),
        ("direct256", "competitors"),
    ]
    for mode in ("questions", "books"):
        counts = draws(panel.owner, mode)
        for metric, tot in zip(
            ("response", "contrast"), aggregate(counts, panel.totals), strict=True
        ):
            for p in MIXES:
                o = errors(tot, p)
                contrasts = pairs + (extra if p in (0.0, 1.0) else [])
                scores = {
                    k: champions(o, pools[k], panel.methods)
                    for k in sorted({v for pair in contrasts for v in pair})
                }
                for u, v in contrasts:
                    effects.append(
                        dict(
                            cluster=mode,
                            metric=metric,
                            strong_share=p,
                            first_set=u,
                            second_set=v,
                            first_count=len(pools[u]),
                            second_count=len(pools[v]),
                            **effect(scores[u], scores[v]),
                        )
                    )
                del o, scores
    return effects


def envelope(panel, pools):
    raw = panel.totals.sum(axis=2)
    result = []
    for name, i in [("response", 1), ("contrast", 3)]:
        for group in (
            "archived",
            "archived_mask",
            "derivative",
            "values",
            "published",
            "competitors",
            "all_direct",
            "same_bytes",
            "with_mask",
        ):
            ix = pools[group]
            names = [panel.methods[k] for k in ix]
            for a, b, labels in lines(raw[:, ix, i].T, names):
                f = panel.methods.index(labels[0])
                left, right = raw[:, f, i]
                denom = raw[:, f, i - 1]

                def at(rate, s=denom, x=left, y=right):
                    p = float(rate)
                    return 100 * np.sqrt(((1 - p) * x + p * y) / ((1 - p) * s[0] + p * s[1]))

                result.append(
                    dict(
                        metric=name,
                        menu=group,
                        count=len(ix),
                        start=float(a),
                        end=float(b),
                        record=labels[0],
                        tied=" ".join(labels[1:]),
                        writer="derivative" if f in pools["derivative"] else "direct",
                        start_error=at(a),
                        end_error=at(b),
                        numerator_ordinary=left,
                        numerator_strong=right,
                        denominator_ordinary=denom[0],
                        denominator_strong=denom[1],
                    )
                )
    return result


def numeric():
    detail = rows("matching_fit")
    count = Counter()
    for r in rows("matching_winner"):
        if r["record"].endswith(("_first", "_second", "_tuned")):
            count[r["choice"]] += 1
    selected = []
    for r in rows("matching_winner"):
        if r["record"].endswith("_tuned"):
            selected.append((r["record"], r["choice"]))
    summary = []
    groups = defaultdict(list)
    for r in detail:
        groups[tuple(r[k] for k in ("method", "width", "schedule", "variant"))].append(r)
    check(len(detail) == 8448 and len(groups) == 176 and len(selected) == 192)
    for k, raw in sorted(groups.items()):
        check(len(raw) == 48)
        x = [r for r in raw if r["valid"] == "1"]
        value = np.array([float(r["max_value"]) for r in raw])
        summary.append(
            dict(
                selector=k[0],
                width=k[1],
                schedule=k[2],
                fit=k[3],
                valid=len(x),
                invalid=48 - len(x),
                valid_books=sum(
                    sum(row["book"] == book for row in x) == 12
                    for book in sorted({row["book"] for row in raw})
                ),
                used_by_tuned=sum(name == "_".join(k) for _, name in selected),
                used_by_all_searches=count["_".join(k)],
                median_peak=float(np.median(value)),
                peak=float(value.max()),
                median_zero_bias=float(np.median([float(r["log_zero"]) for r in raw])),
                median_ordinary=(
                    float(np.median([np.sqrt(float(r["rel2"])) for r in x])) if x else ""
                ),
                median_double=(
                    float(np.median([np.sqrt(float(r["strong2"])) for r in x])) if x else ""
                ),
            )
        )
    check(sum(r["used_by_tuned"] for r in summary) == 192)
    return summary


def ranks():
    data = rows("matching_rank")
    fit = rows("matching_fit")
    fields = ("book", "head", "method", "width", "schedule")

    def key(r):
        return tuple(r[k] for k in fields)

    by = {(key(r), r["variant"]): r for r in fit}
    check(len(data) == len(set(map(key, data))) == 384)
    output = []
    for r in data:
        raw = by[key(r), "published"]
        ridge = by[key(r), "raw_r1e-06"]
        check(raw["max_value"] == r["max_value"] and int(raw["valid"]) == int(r["valid"]))
        check(ridge["max_value"] == r["ridge_peak"])
        check(
            (int(r["copies"]) > 0)
            == (int(r["repeated_groups"]) > 0)
            == (int(r["largest_group"]) > 1)
        )
    for n in ("128", "256"):
        for name in ("rms", "surgeon", "both"):
            group = [r for r in data if r["width"] == n and name in ("both", r["method"])]
            for duplicate in (0, 1):
                subset = [r for r in group if int(int(r["copies"]) > 0) == duplicate]
                output.append(
                    dict(
                        width=n,
                        selector=name,
                        duplicates=duplicate,
                        total=len(subset),
                        exceeds_65504=sum(float(r["max_value"]) > 65504 for r in subset),
                        invalid=sum(r["valid"] == "0" for r in subset),
                        additional_bf_duplicates=sum(
                            int(r["packed_copies"]) > int(r["copies"])
                            for r in subset
                            if r["packed_copies"]
                        ),
                        max_value=max((float(r["max_value"]) for r in subset), default=""),
                        max_stabilized=max((float(r["ridge_peak"]) for r in subset), default=""),
                    )
                )
    return output


def run(mode):
    check(mode in ("export", "verify", "replay"))
    check_seals("RAYS-RESULTS", "MATCHING-READY", "MATCHING-READ", "MATCHING-ANALYSIS")
    if mode != "export":
        check_seals("MATCHING-RESULTS")
    panel, pools, controls = setup()
    table, sources = measurements(panel, pools, controls)
    env = envelope(panel, pools)
    stats = numeric()
    for name, data in [
        ("scores", table),
        ("origins", sources),
        ("frontier", env),
        ("numerics", stats),
        ("rank_groups", ranks()),
        ("effects", intervals(panel, pools)),
    ]:
        emit(name, data, mode)
        print(mode, name, len(data), flush=True)
    for r in env:
        if r["menu"] == "same_bytes":
            print(r["metric"], r["record"], r["start"], r["end"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
