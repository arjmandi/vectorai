"""Paired first choices, before the final head. No reserved examples or question-conditioned fits."""

import hashlib
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from angular_wire import read, tag, write
from counter_data import split
from relation_assets import shared
from relation_law import posterior
from relation_order import shortest
from relative_pilot import CONFIG, MODES
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_trial import bytecheck
from turn_wire import values

from common import save_json

RATES = (768, 896)
PROFILE = {**CONFIG, "divisor": 128}


def observe(assets, raw):
    m, _, p, d, *_ = assets
    h = context(m, embeddings(m)[raw.ids])
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    return g, x, labels, region


def frame(bank, raw, signal, cap, info):
    _, tok, p, _, _, _, public = bank
    g, x, labels, region = signal
    start = clock()
    w, rate = write(p, g, x, cap, region=region, **PROFILE)
    bytecheck(dict(rate=rate), cap)
    wt = tag(w, "field")
    prep = clock() - start
    t = clock()
    pkt = read(wt, p)
    np.testing.assert_array_equal(g, pkt["g"])
    parse = clock() - t
    group = p["groups"][g]
    ref = group == raw.ids[:, None]
    positions = info["positions"]
    expected = (
        values(p, g, pkt["level"], pkt["gain"])["expected"] - pkt["center"][:, None, :] / 1024
    )
    s = pkt["signs"]
    signs = np.where(expected >= 0, 1, -1)
    agree = ((signs * s[:, None, :]) >= 0).all(2) & (group > 0)
    outcome = {}
    for mode in MODES:
        t = clock()
        q, calls = posterior(pkt, p, public, mode)
        elapsed = clock() - t
        y = group[np.arange(len(g)), q.argmax(axis=1)]
        errors = y != raw.ids
        changes = []
        for j in positions:
            mass = float(q[j, ref[j]].sum())
            changes.append(
                dict(
                    i=int(j),
                    target=int(j in info["targets"]),
                    correct=int(not errors[j]),
                    confidence=mass,
                    read=decoded(tok, y[j : j + 1])[:22],
                )
            )
        outcome[mode] = dict(
            solve_s=elapsed,
            calls=calls,
            errors=int(errors.sum()),
            wrong=np.flatnonzero(errors).tolist(),
            changes=changes,
        )
    diagnostics = []
    for j in positions:
        diagnostics.append(
            dict(
                i=int(j),
                region=int(g[j]),
                truth=decoded(tok, raw.ids[j : j + 1])[:22],
                present=int(ref[j].sum()),
                signs=int(np.count_nonzero(s[j])),
                compatible=int(agree[j].sum()),
                fit=int((agree[j] & ref[j]).sum()),
            )
        )
    meta = dict(
        rate=rate,
        encode_s=prep,
        parse_s=parse,
        digest=hashlib.sha256(wt).hexdigest(),
        inverse_errors=int((labels != raw.ids).sum()),
        outside=int((~ref.any(1)).sum()),
        diagnostics=diagnostics,
        outcomes=outcome,
    )
    return wt, pkt, meta


def main():
    start = clock()
    bank = shared()
    sets, meta = split(bank[1])
    out = []
    for i, docs in enumerate(sets["dev"]):
        signals = [observe(bank, d) for d in docs]
        ref = meta["dev"]["rows"][i]
        for cap in RATES:
            (wa, a, aa), (wb, b, bb) = [
                frame(bank, d, x, cap, ref) for d, x in zip(docs, signals, strict=True)
            ]
            sites = np.array(ref["positions"])
            same_g = a["g"][sites] == b["g"][sites]
            same_s = (a["signs"][sites] == b["signs"][sites]).all(axis=1)
            same_c = (a["center"][sites] == b["center"][sites]).all(axis=1)
            pairs = {}
            for mode in MODES:
                first, second = [r["outcomes"][mode] for r in (aa, bb)]
                correct = [
                    int(x["correct"] and y["correct"])
                    for x, y in zip(first["changes"], second["changes"], strict=True)
                ]
                pairs[mode] = dict(
                    n=len(correct),
                    changed_both=sum(correct),
                    errors=first["errors"] + second["errors"],
                )
            out.append(
                dict(
                    i=i,
                    cap=cap,
                    n=len(docs[0].ids),
                    equal=wa == wb,
                    same_regions=int(same_g.sum()),
                    same_probes=int((same_g & same_s & same_c).sum()),
                    total=len(sites),
                    before=aa,
                    after=bb,
                    positions=pairs,
                )
            )
            print(
                i,
                cap,
                len(sites),
                same_g.sum(),
                *[p["changed_both"] for p in pairs.values()],
                flush=True,
            )
    save_json(
        ROOT / "counter-screen.json", dict(records=out, profile=PROFILE, elapsed_s=clock() - start)
    )


if __name__ == "__main__":
    main()
