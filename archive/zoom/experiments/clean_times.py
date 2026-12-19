"""Replay complete group traces, verify drift and compare the actual live quality and costs."""

import json

import numpy as np

from experiments.clause_inference import write
from experiments.clean_choose import SELECT, comparisons
from experiments.clean_fetch import array, overlap
from experiments.clean_live import DIR, JOBS
from src.clause_data import read
from src.clean_serve import additive
from src.clean_stat import facts, resample, summarize
from src.opinion_buy import order


def load(book):
    root = DIR / "test"
    groups = order(book.text)
    time = {name: [] for name in JOBS}
    carry = {}
    n = book.ptr[-1]
    d = len(book.keys)
    for name in JOBS:
        carry[name] = (
            np.full((n, d), np.nan),
            np.zeros((n, d), np.int8),
            np.empty((3, n, d), bool),
        )
    for g, ids in enumerate(groups):
        where = np.concatenate([np.arange(book.ptr[v], book.ptr[v + 1]) for v in ids])
        with np.load(root / f"observed_{g}.npz") as f:
            assert np.array_equal(f["ids"], ids) and sorted(f["jobs"]) == sorted(JOBS)
            for record in json.loads(f["invoice"].item()):
                k = record["method"]
                assert k == f["jobs"][record["number"]] and record["group"] == g
                time[k].append(record)
                u, v, z = carry[k]
                u[where] = f[k + "_u"]
                v[where] = f[k + "_v"]
                z[:, where] = f[k + "_z"]
    assert all(len(t) == len(groups) for t in time.values())
    assert all(np.isfinite(u).all() for u, _, _ in carry.values())
    return time, carry


def summary(time):
    setup = json.loads((DIR / "test" / "setup.json").read_bytes())
    totals = {}
    for name, rows in time.items():
        total = {
            k: sum(r[k] for r in rows)
            for k in (
                "read_s",
                "post_s",
                "view_s",
                "emit_s",
                "total_s",
                "n",
                "questions",
                "input_tokens",
                "passes",
                "bytes",
            )
        }
        assert np.isclose(
            sum(total[k] for k in ("read_s", "post_s", "view_s", "emit_s")), total["total_s"]
        )
        assert len({r["cold"] for r in rows}) == 1
        total.update(
            method=name,
            setup_s=rows[0]["cold"],
            cold_s=total["total_s"] + rows[0]["cold"],
            peak_process=max(r["peak"] for r in rows),
            imports=setup["imports"],
            verification=setup["verification"],
            seconds_per_document=total["total_s"] / total["n"],
        )
        totals[name] = total
    return totals


def ratios(time, totals):
    n = len(time["one_new"])
    draw = np.random.default_rng(481).multinomial(n, np.full(n, 1.0 / n), size=5000)
    for main in ("one_new", "early_new", "one_direct", "early_direct", "shared"):
        for control in JOBS:
            if control == main:
                continue
            for key, field in (("warm", "total_s"), ("cold", "cold_s")):

                def subtotal(k, key=key):
                    s = draw @ np.array([v["total_s"] for v in time[k]])
                    return s + (totals[k]["setup_s"] if key == "cold" else 0.0)

                gain = subtotal(control) / subtotal(main)
                point = totals[control][field] / totals[main][field]
                low, high = np.quantile(gain, [0.025, 0.975])
                yield dict(
                    method=main,
                    against=control,
                    clock=key,
                    rows=n,
                    speedup=point,
                    low=low,
                    high=high,
                )


def references(b, a):
    cut = json.loads(SELECT.read_bytes())
    for name in ("laya", "batch17"):
        u, v, tau = array(name, b, a)
        yield name, u, v, tau
    for name, u, v, _, _c in comparisons(b, "test", "first"):
        if name in JOBS:
            yield name, u, v, cut[name]


def grade(b, a, traces):
    clean = np.array([v["clean"] for v in overlap(b)], bool)
    subsets = {"official": np.ones(len(b), bool), "clean": clean}
    parity = []
    quality = {}
    samples = {}
    for key, s, p, tau in references(b, a):
        u, v, z = traces[key]
        ref = additive(b, s)
        fresh = additive(b, u)
        if not np.array_equal(z, fresh):
            raise ArithmeticError("Lost a served selection")
        parity.append(
            dict(
                method=key,
                score_max=abs(s - u).max(),
                score_mean=abs(s - u).mean(),
                above_1e3=(abs(s - u) > 1.0e-3).sum(),
                polarity=(v != p).sum(),
                paid_polarity=((v != p) & (u >= tau) & (s >= tau)).sum(),
                positive=((u >= tau) != (s >= tau)).sum(),
                changed_cards=(z != ref).any(1).sum(),
                changed_spans=(z != ref).sum(),
            )
        )
        f = facts(b, a, u, v, tau, {"add": z})
        for group, idx in subsets.items():
            row = summarize(b, a, u, idx, f)
            quality[group, key] = dict(method=key, split=group, documents=idx.sum(), tau=tau, **row)
            samples[group, key] = resample(b, a, u, idx, f)
        print("checked", key, parity[-1]["positive"], parity[-1]["changed_cards"], flush=True)
    assert len(quality) == len(JOBS) * 2
    diff = []
    for group in subsets:
        for main in ("one_new", "early_new", "one_direct", "early_direct", "shared"):
            for name in JOBS:
                if main == name:
                    continue
                for metric in (
                    "topic_ap",
                    "pair_ap",
                    "f1",
                    "signed",
                    "false",
                    "add",
                    "add_48",
                    "add_112",
                    "add_224",
                ):
                    x = quality[group, main][metric]
                    y = quality[group, name][metric]
                    low, high = np.quantile(
                        samples[group, main][metric] - samples[group, name][metric], [0.025, 0.975]
                    )
                    diff.append(
                        dict(
                            split=group,
                            method=main,
                            against=name,
                            metric=metric,
                            first=x,
                            control=y,
                            delta=x - y,
                            low=low,
                            high=high,
                        )
                    )
    return parity, list(quality.values()), diff


def run():
    b = read("test")
    time, traces = load(b)
    totals = summary(time)
    for label, items in [
        ("time", list(totals.values())),
        ("groups", [x for seq in time.values() for x in seq]),
        ("ratios", list(ratios(time, totals))),
    ]:
        write("clean_live_" + label, items)
    parity, quality, diffs = grade(b, b.marks(release=True), traces)
    for label, items in [("parity", parity), ("scores", quality), ("diff", diffs)]:
        write("clean_live_" + label, items)


if __name__ == "__main__":
    run()
