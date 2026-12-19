"""Paired batch and relative-measurement screen on all 14 development sources."""

import hashlib
from time import perf_counter as clock

import angular_wire
import numpy as np
import relative_wire
from angular_bias import angular, inputs
from relation_assets import shared
from relation_blocks import collection
from relation_law import posterior
from relation_order import shortest
from relative_law import predictions
from relative_pilot import CONFIG, MODES
from surface_fit import ROOT
from surface_public import context, embeddings
from turn_trial import bytecheck

from common import save_json

CAP = 1792
MENU = tuple((d, k) for d in (2, 128) for k in ("plain", "individual", "spread"))


def encode(p, g, x, region, d, kind):
    t = clock()
    module = angular_wire if kind == "plain" else relative_wire
    cfg = {} if kind == "plain" else dict(kind=kind, budget=240)
    w, r = module.write(p, g, x, CAP, region=region, divisor=d, **CONFIG, **cfg)
    bytecheck(dict(rate=r), CAP)
    wt = module.tag(w, "field")
    prep = clock() - t
    t = clock()
    pkt = module.read(wt, p)
    np.testing.assert_array_equal(g, pkt["g"])
    assert pkt["divisor"] == d
    return pkt, dict(
        sha256=hashlib.sha256(wt).hexdigest(), write_s=prep, parse_s=clock() - t, rate=r
    )


def results(pkt, p, public, modes=MODES):
    if "sites" in pkt:
        yield from predictions(pkt, p, public, modes)
    else:
        for mode in modes:
            yield mode, *posterior(pkt, p, public, mode)


def run(i, doc, bank):
    start = clock()
    m, _, p, d, _, _, public = bank
    h = context(m, embeddings(m)[doc.ids])
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    a = p["groups"][g]
    outside = int((a != doc.ids[:, None]).all(1).sum())
    pre = clock() - start
    arms = {}
    for div, kind in MENU:
        pkt, entry = encode(p, g, x, region, div, kind)
        out = {}
        t = clock()
        for method, q, calls in results(pkt, p, public):
            duration = clock() - t
            y = a[np.arange(len(g)), q.argmax(axis=1)]
            mass = (q * (a == labels[:, None])).sum(1)
            out[method] = dict(
                seconds=duration,
                calls=calls,
                sites=np.flatnonzero(y != doc.ids).tolist(),
                nll=float(-np.log(np.maximum(1.0e-30, mass)).mean()),
                objective=int((y != labels).sum()),
            )
            t = clock()
        arms[f"{div}-{kind}"] = dict(**entry, results=out)
    r = dict(
        i=i,
        uid=doc.uid,
        n=len(g),
        cap=CAP,
        config=CONFIG,
        outside=outside,
        inverse_errors=int((labels != doc.ids).sum()),
        pre_s=pre,
        elapsed_s=clock() - start,
        arms=arms,
    )
    save_json(ROOT / "relative-development" / f"{i:02}.json", r)
    print(i + 1, 14, round(r["elapsed_s"], 2), flush=True)


def main():
    bank = shared()
    for i, doc in enumerate(collection(bank[1])[0]["dev"]):
        run(i, doc, bank)


if __name__ == "__main__":
    main()
