"""Paired development mask evidence. No held requests or test labels."""

import hashlib
from math import comb
from time import perf_counter as clock

import numpy as np
from pier_story import document
from pool_features import prepare
from pool_field import Field, identify, observed
from pool_wire import BITS, features, pack_observations, read
from qa_rate import combine
from surface_field import Field as Surface
from surface_fit import ROOT, objects
from surface_public import context, embeddings
from surface_regions import load
from surface_wire import pack, unpack

from common import save_json


def exact_bound(n, k):
    total = sum(comb(n, j) for j in range(k + 1))
    return (total - 1).bit_length()


def group_info(packet, truth, ideal):
    y = packet["y"]
    parts = packet["link"]
    feasible, forced, ok = identify(parts, y)
    ambiguous = np.flatnonzero(feasible & ~forced)
    record = dict(
        eligible=int(feasible.sum()),
        forced=int(forced.sum()),
        valid=int(ok),
        positive=int(y.sum()),
        missed=int((~feasible & truth).sum()),
        extra=int((feasible & ~truth).sum()),
        unique=bool(ok and not len(ambiguous)),
        damage=int(((observed(parts, truth, len(y)) > 0) != y).sum()),
        different_sign=int(((observed(parts, ideal, len(y)) > 0) != y).sum()),
    )
    if ok and len(ambiguous):
        other = feasible.copy()
        other[ambiguous[0]] = False
        assert np.array_equal(observed(parts, other, len(y)) > 0, y)
        record["ambiguous_site"] = int(ambiguous[0])
        if feasible.sum() <= 64:
            record["first"] = np.flatnonzero(feasible).tolist()
            record["second"] = np.flatnonzero(other).tolist()
    return record


def outcome(f, method, truth, init, signs):
    start = clock()
    mask = f.predict(method)
    y = f.output(mask)
    elapsed = clock() - start
    good = y == truth
    return dict(
        correct=int(good.sum()),
        from_initial=int((good & ~init).sum()),
        lost=int((~good & init).sum()),
        sign_errors=int((mask != signs).sum()),
        wrong=np.flatnonzero(~good).tolist(),
        flips=np.flatnonzero(mask).tolist(),
        solve_s=elapsed,
    )


def run(g, x, u, p, d, cap, bits, truth):
    t = clock()
    info = features(g, x, u, d, p, cap, bits)
    base = clock() - t
    top = info["ids"][:, :2]
    true_second = top[:, 1] == truth
    negative = info["z"] < 0.0
    init = top[:, 0] == truth
    missed = ~init & ~true_second
    count = int((~init).sum())
    out = dict(
        available=int((~missed).sum()),
        initial=len(g) - count,
        errors=np.flatnonzero(~init).tolist(),
        sign_errors=int((negative != true_second).sum()),
        sign_correct=int(np.sum(top[np.arange(len(g)), negative.astype(int)] == truth)),
        ranks_missing=np.flatnonzero(missed).tolist(),
        lower_if_any_mask=exact_bound(len(g), count),
        rate=info["rate"],
        bits=bits,
        kinds={},
    )
    for kind in ("minimum", "sum", "separate"):
        name = "individual" if kind == "separate" else "field"
        t = clock()
        wire = pack_observations(info, p, kind, name)
        elapsed = base + clock() - t
        assert len(wire) == cap
        t = clock()
        packet = read(wire, p)
        f = Field(packet)
        read_s = clock() - t
        assert np.array_equal(f.ids, top)
        methods = (
            ("individual",)
            if kind == "separate"
            else ("once", "bp", "damped", "euler", "field", "possible", "forced", "cover")
        )
        entry = out["kinds"][kind] = dict(
            sha256=hashlib.sha256(wire).hexdigest(), fit_s=elapsed, parse_s=read_s, methods={}
        )
        if kind != "separate":
            entry["logic"] = group_info(packet, true_second, negative)
        for method in methods:
            entry["methods"][method] = outcome(f, method, truth, init, negative)
    return out


def main():
    m, tok, p, d = objects()
    p = combine({**p, **load()})
    cap = 1280
    report = {}
    for i, tag in enumerate(("before", "after")):
        doc = document(tok, i)
        h = context(m, embeddings(m)[doc.ids])
        start = clock()
        g, x, u = prepare(h, m, p, d)
        setup = clock() - start
        w, cost = pack(g, x, p, cap)
        row = Surface(p, unpack(w, p))
        baseline = int((row.selected(row.base) == doc.ids).sum())
        stats = report[tag] = dict(n=len(g), cap=cap, setup=setup, individual=baseline, rates={})
        print(tag, baseline, len(g), flush=True)
        for b in BITS:
            r = stats["rates"][str(b)] = run(g, x, u, p, d, cap, b, doc.ids)
            low = r["kinds"]["minimum"]
            z = low["logic"]
            print(
                b,
                r["initial"],
                r["available"],
                r["sign_correct"],
                z["eligible"],
                z["forced"],
                *[low["methods"][k]["correct"] for k in ("once", "bp", "field", "cover")],
                r["kinds"]["sum"]["methods"]["field"]["correct"],
                r["kinds"]["separate"]["methods"]["individual"]["correct"],
                flush=True,
            )
    save_json(ROOT / "pool-pilot.json", report)


if __name__ == "__main__":
    main()
