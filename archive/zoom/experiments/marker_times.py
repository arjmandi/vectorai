"""Reassemble served groups, verify live purchases and compare complete invoices."""

import json
import sys

import numpy as np

from src.clause_data import read
from src.clean_serve import additive
from src.clean_stat import averages, facts, summarize
from src.marker_plan import Panel, panels
from src.opinion_buy import order

from .clean_choose import SELECT
from .clean_fetch import overlap
from .clean_times import load as prior_runs
from .common import write
from .marker_fit import stored
from .marker_grade import sample
from .marker_inputs import AREA, cache
from .marker_live import JOBS
from .marker_replay import PURCHASE, exposed, policy

STAGES = ("first", "prepare", "allocate", "expert", "update", "view", "emit")
TOTAL = (
    *STAGES,
    "seconds",
    "n",
    "statements",
    "bytes",
    "specialty",
    "specialty_tokens",
    "specialty_padded",
    "released",
    "all_input",
    "input_tokens",
    "passes",
    "groups",
    "windows",
)
PACKED = ("laya", "batch17")
REPORT = ("primary_8", "primary_16", "primary_32", "one_new", "constant_8", "statement_8")


def load(stage, b, data, sets):
    root = AREA / ("live-" + stage)
    s = json.loads((root / "setup.json").read_bytes())
    groups = order(b.text)
    if stage == "pilot":
        groups = [groups[0][:1]]
    times = {k: [] for k in JOBS}
    carry = {}
    n = b.ptr[-1]
    d = len(b.keys)
    for k in JOBS:
        carry[k] = (
            np.full((n, d), np.nan),
            np.zeros((n, d), np.int8),
            np.empty((3, n, d), bool),
            np.zeros(len(data["text"]), bool),
            np.zeros(n * d, bool),
        )
    gen = np.random.default_rng(7753)
    for g, ids in enumerate(groups):
        q = sets[g]
        active = np.concatenate([np.arange(b.ptr[v], b.ptr[v + 1]) for v in ids])
        with np.load(root / f"group_{g}.npz") as f:
            if (
                not np.array_equal(f["ids"], ids)
                or not np.array_equal(q.docs, ids)
                or not np.array_equal(f["jobs"], gen.permutation(JOBS))
            ):
                raise ValueError("Mismatched groups")
            for r in json.loads(f["invoice"].item()):
                k = r["method"]
                if r["group"] != g or k != f["jobs"][r["number"]]:
                    raise ValueError("Mismatched service")
                times[k].append(r)
                p, t, view, paid, shown = carry[k]
                p[active] = f[k + "_p"]
                t[active] = f[k + "_t"]
                view[:, active] = f[k + "_view"]
                buy = f[k + "_orders"]
                visible = f[k + "_shown"]
                if k not in (*PACKED, "one_new"):
                    if not np.array_equal(q.work.ready(buy), visible):
                        raise ArithmeticError("Visible without full payment")
                    paid[q.slots] = buy
                    shown[q.markers] = visible
                    if int(np.sum(data["tokens"][q.slots[buy]])) != r["specialty_tokens"]:
                        raise ArithmeticError("Invalid input charge")
                elif buy.size or visible.size:
                    raise ArithmeticError("Unexpected paid pass")
                if r["specialty"] != buy.sum() or r["released"] != visible.sum():
                    raise ArithmeticError("Invoice drift")
                if r["n"] != len(ids) or r["statements"] != len(ids) * d:
                    raise ArithmeticError("Missing query")
    if any(len(t) != len(groups) for t in times.values()):
        raise ArithmeticError("Incomplete panel")
    return s, times, carry


def summary(s, times):
    out = {}
    for name, cases in times.items():
        total = {k: sum(r[k] for r in cases) for k in TOTAL}
        if (
            len({r["cold"] for r in cases}) != 1
            or len({r["threshold"] for r in cases}) != 1
            or not np.isclose(total["seconds"], sum(total[k] for k in STAGES))
        ):
            raise ArithmeticError("Malformed invoice")
        out[name] = dict(
            method=name,
            **total,
            setup=cases[0]["cold"],
            cold_s=total["seconds"] + cases[0]["cold"],
            imports=s["imports"],
            artifacts=s["artifacts"],
            peak=max(r["peak"] for r in cases),
            per_document=total["seconds"] / total["n"],
            threshold=cases[0]["threshold"],
        )
    return out


def ratios(times, totals):
    n = len(times["one_new"])
    draw = np.random.default_rng(7754).multinomial(n, [1 / n] * n, size=5000)
    warm = {k: draw @ np.array([r["seconds"] for r in rows]) for k, rows in times.items()}
    for first in REPORT:
        for alt in JOBS:
            if first == alt:
                continue
            for key, metric in [("warm", "seconds"), ("cold", "cold_s")]:

                def value(k, key=key):
                    return warm[k] + (totals[k]["setup"] if key == "cold" else 0)

                speed = value(alt) / value(first)
                lo, hi = np.quantile(speed, [0.025, 0.975])
                yield dict(
                    method=first,
                    control=alt,
                    clock=key,
                    groups=n,
                    speed=totals[alt][metric] / totals[first][metric],
                    low=lo,
                    high=hi,
                )


def verify(b, sets, carry, totals, prior):
    orders = stored(PURCHASE)
    reference = stored(AREA / "resolved-test.npz")
    spec = policy()
    cutoff = json.loads(SELECT.read_bytes())
    for name in JOBS:
        p, t, view, paid, shown = carry[name]
        if not np.isfinite(p).all() or not np.array_equal(view, additive(b, p)):
            raise ArithmeticError("Invalid served screens")
        if not np.array_equal(exposed(sets, paid), shown):
            raise ArithmeticError("Reassembly changed availability")
        want = orders["none" if name in (*PACKED, "one_new") else name]
        release = exposed(sets, want)
        if name in PACKED:
            x, y, z = prior[name]
            tau = 0.88
        else:
            y = reference["sign"]
            x = np.where(release, reference[spec["update"]], reference["before"]).reshape(y.shape)
            z = additive(b, x)
            tau = cutoff[name] if name == "one_new" else spec["thresholds"][name.split("_")[0]]
        if totals[name]["threshold"] != tau:
            raise ArithmeticError("Acceptance rule changed")
        off = view != z
        changed = np.maximum.reduceat(off, b.ptr[:-1], axis=1)
        yield dict(
            method=name,
            reference="ordered" if name in PACKED else "masked",
            paid=int(paid.sum()),
            released=int(shown.sum()),
            request_flips=int((paid != want).sum()),
            marker_flips=int((shown != release).sum()),
            score_max=np.abs(p - x).max(),
            score_mean=np.abs(p - x).mean(),
            above_1e3=(np.abs(p - x) > 0.001).sum(),
            polarity=(t != y).sum(),
            signed_flips=((t != y) & (p >= tau) & (x >= tau)).sum(),
            accepted_flips=((p >= tau) != (x >= tau)).sum(),
            card_flips=changed.sum(),
            span_flips=off.sum(),
        )


def quality(b, sets, carry, totals):
    ans = b.marks(release=True)
    mask = np.array([r["clean"] for r in overlap(b)], bool)
    subsets = {"clean": mask, "official": np.ones(len(b), bool), "similar": ~mask}
    stats = []
    bootstrap = {}
    draw = sample(b, sets)
    results = {}
    for k, (p, t, z, _, _) in carry.items():
        tau = totals[k]["threshold"]
        values = facts(b, ans, p, t, tau, {"add": z})
        for split, keep in subsets.items():
            summary = summarize(b, ans, p, keep, values)
            stats.append(dict(method=k, split=split, n=keep.sum(), threshold=tau, **summary))
            results[k, split] = summary
            bootstrap[k, split] = averages(values, draw * keep)
    diff = []
    for split in ("clean", "official"):
        for first in REPORT:
            for alt in JOBS:
                if alt == first:
                    continue
                for m in ("f1", "signed", "add", "hit", "false", "all_required", "pair_ap"):
                    a, c = results[first, split][m], results[alt, split][m]
                    x = bootstrap[first, split][m] - bootstrap[alt, split][m]
                    lo, hi = np.quantile(x, [0.025, 0.975])
                    diff.append(
                        dict(
                            split=split,
                            method=first,
                            control=alt,
                            metric=m,
                            a=a,
                            b=c,
                            delta=a - c,
                            low=lo,
                            high=hi,
                        )
                    )
    return stats, diff


def run(stage):
    split = "test" if stage == "test" else "dev"
    b = read(split)
    data = stored(cache(split))
    groups = order(b.text)
    if stage == "pilot":
        sets = [Panel.load(b, data, groups[0][:1])]
    else:
        sets = panels(b, data, groups)
    setup, times, carry = load(stage, b, data, sets)
    totals = summary(setup, times)
    pairs = list(ratios(times, totals))
    if stage == "pilot":
        print(totals["primary_8"], len(pairs))
        return
    write("marker_live_time", list(totals.values()))
    write("marker_live_groups", [r for v in times.values() for r in v])
    write("marker_live_ratios", pairs)
    print("verified work", len(times["all"]), totals["primary_8"]["specialty"], flush=True)
    _, old = prior_runs(b)
    report = list(verify(b, sets, carry, totals, old))
    write("marker_live_parity", report)
    for row in report:
        print(
            row["method"],
            row["request_flips"],
            row["accepted_flips"],
            row["span_flips"],
            flush=True,
        )
    scores, diff = quality(b, sets, carry, totals)
    write("marker_live_scores", scores)
    write("marker_live_diff", diff)


if __name__ == "__main__":
    run("pilot" if "pilot" in sys.argv else "test")
