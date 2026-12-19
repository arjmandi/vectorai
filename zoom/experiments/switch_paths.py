"""Exchange existing bids and quotations under complete, independently checked prefixes."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.sumac import MODES
from src.sumac_data import table
from src.switch import BUDGET, CASES, KEYS, archive, packet, publish
from src.switch_paths import TRACKS, TRIES, label, longest, report, set_opening
from src.velocity_store import check_seals

GATES = (
    "SWITCH-PLAN",
    "SWITCH-CALIBRATION",
    "SWITCH-FIT",
    "SWITCH-LIVE",
    "SWITCH-GRADE",
    "SWITCH-SERVED",
    "SWITCH-AUDITED",
    "SWITCH-RESULTS",
    "CASHEW-GRADED",
    "CASHEW-GRADE-CORE",
    "SWITCH-PATHS-PLAN",
    "SWITCH-PATHS-CODE",
)


def services():
    from src.cashew import load
    from src.cashew_queue import permutation
    from src.cherry import bid
    from src.pecan_complete import groups, panel

    docs, asks = load("check")
    draws = panel(groups(asks), BUDGET)
    plans = {k: packet(*k) for k in CASES}
    traces = {k: packet(*k, True) for k in CASES}
    first = plans["solve", 0]
    for (m, s), z in plans.items():
        check(all(np.array_equal(z[k], first[k]) for k in KEYS))
        check(
            all(
                np.array_equal(z[k], plans[m, 0][k])
                for k in ("nonempty", "choices", "endpoints", "score")
            )
        )
        check(np.array_equal(z["offers"], bid(z["score"])[permutation(len(asks), s)]))
        e = traces[m, s]
        u, _ = set_opening(e, z["offers"])
        check(np.array_equal(u["offers"], e["offers"]) and np.array_equal(u["price"], e["price"]))
        check(np.array_equal((e["credit"] > 0).sum(1), e["depth"]))
        live = z["credit"] > 0
        check(np.array_equal(z["raw"][live], e["raw"][live]))
    return docs, asks, draws, plans, traces


def paths(draws, plans, traces, certified):
    from src.guava import Bursts
    from src.pecan import rates, verify

    rows = []
    work = {}
    for track in TRACKS:
        if track != "own":
            common = longest(traces.values(), track == "reverse")
        for m, s in CASES:
            z = plans[m, s]
            base = traces[m, s] if track == "own" else common
            e, full = set_opening(base, z["offers"])
            reach = draws.visit(rates(full))
            missed = reach > e["depth"]
            tag = label(track, m, s)
            row = dict(
                track=track,
                bids=m,
                shuffle=s,
                known=int(e["depth"].sum()),
                required=int(reach.sum()),
                missing=int(missed.sum()),
            )
            if missed.any():
                check(track != "own")
                rows.append(dict(row, assigned=0, depth_changes=-1, replaced=-1))
                print("incomplete", tag, flush=True)
                continue
            if certified:
                v, b = verify(draws, full, e["depth"])
                check(np.array_equal(v, reach) and np.array_equal(b, draws.budget))
            if track == "own":
                check(np.array_equal(reach, e["depth"]))
            t = Bursts.make(e["price"], e["depth"])
            initial = t.tally(len(reach), BUDGET)
            check(initial.sum() == BUDGET and (initial <= reach).all())
            w = np.zeros_like(e["credit"], bool)
            i, k = np.nonzero(np.arange(8) < initial[:, None])
            j = e["order"][i, k]
            check((j >= 0).all() and (j < 8).all() and (e["credit"][i, j] > 0).all())
            w[i, j] = True
            check(np.array_equal(w.sum(1), initial))
            moved = int((initial != z["depth"]).sum())
            replaced = int((w & (z["credit"] == 0)).sum())
            if track == "own":
                check(not moved and not replaced)
            rows.append(
                dict(row, assigned=int(draws.budget.sum()), depth_changes=moved, replaced=replaced)
            )
            work[tag] = (t, initial, e)
            print("certified" if certified else "prepared", tag, flush=True)
    return rows, work


def grade(public, raw, work):
    # No label access until after support is established on every draw.
    from src import mango, quince
    from src.cashew_grade import select, value, words
    from src.guava import verify

    from .ash_grade import sets
    from .ash_read import population
    from .common import score

    docs, asks, draws, plans, _ = raw
    data, ix = population("check")
    check(docs == list(data.docs) and asks == [data.queries[j] for j in ix])
    d = mango.reopen("check")
    q = quince.reopen("check")
    mask = sets(d["ids"] == data.labels[ix, None], q["opening"])
    check(np.array_equal(d["item"], ix) and np.array_equal(d["ids"], plans["solve", 0]["ids"]))
    counts = np.column_stack(
        [
            np.bincount(draws.cluster[v], minlength=48)
            for v in (np.ones(len(ix), bool), np.ones(len(ix), bool), mask["late"], mask["hard"])
        ]
    )
    check(np.array_equal(draws.weight @ counts, public["count"]))
    out = {}
    lifted = {}
    for track in TRACKS:
        for m, s in CASES:
            tag = label(track, m, s)
            if tag not in work:
                continue
            t, initial, e = work[tag]
            fingerprint = tag if track == "own" else track
            # At fixed full-model replies the zero-to-final score table does
            # not depend on prices. Prices determine which prefixes are used.
            if fingerprint not in lifted:
                steps = int(e["depth"].max()) + 1
                y = np.empty((len(ix), steps, len(MODES), 4))
                original = plans[m, s]
                for j, p in enumerate(MODES):
                    z = plans[p, 0]
                    if p == m and track == "own":
                        choices, where = select(z, e, initial)
                        check(np.array_equal(choices, original["chosen"]))
                        check(np.array_equal(words(where, data.docs), original["tags"][:, :3]))
                    for k in range(steps):
                        _, where = select(z, e, np.minimum(k, e["depth"]))
                        y[:, k, j] = value(words(where, data.docs), data, ix, mask, score)[:, :4]
                lifted[fingerprint] = y.reshape(len(ix), steps, -1)
            y = lifted[fingerprint]
            total, b = t.apply(draws.cluster, draws.weight.astype("d"), draws.budget, y)
            check(np.array_equal(b, draws.budget))
            verify(
                e["price"],
                e["depth"],
                t,
                draws.cluster,
                draws.weight,
                draws.budget,
                y,
                total,
                TRIES,
            )
            check(np.allclose(y[np.arange(len(ix)), initial].sum(0), total[0], rtol=0, atol=1e-8))
            out[tag] = total.reshape(len(b), len(MODES), 4)
    return out


def read(name):
    with np.load(RESULTS / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


def run(stage, mode):
    check(stage in ("cover", "grade") and mode in ("export", "verify", "replay"))
    export = mode == "export"
    check_seals(*GATES)
    if stage == "cover":
        check(mode != "replay")
        if not export:
            check_seals("SWITCH-PATHS-COVER")
        raw = services()
        r, _ = paths(*raw[2:], True)
        publish("paths_coverage", r, export)
        return
    check_seals("SWITCH-PATHS-COVER")
    if not export:
        check_seals("SWITCH-PATHS-RESULTS")
    public = read("cashew_draws")
    if mode == "replay":
        y = read("switch_paths_draws")
    else:
        raw = services()
        rows, work = paths(*raw[2:], False)
        publish("paths_coverage", rows, False)
        y = grade(public, raw, work)
        archive("switch_paths_draws", y, export, RESULTS)
    ok = {
        label(r["track"], r["bids"], int(r["shuffle"]))
        for r in table("switch_paths_coverage")
        if r["missing"] == "0"
    }
    check(ok == set(y))
    scores, parts = report(y, public, read("switch_draws"))
    publish("paths_scores", scores, export)
    publish("paths_effects", parts, export)
    print(mode, len(scores), len(parts))


if __name__ == "__main__":
    run(*sys.argv[1:])
