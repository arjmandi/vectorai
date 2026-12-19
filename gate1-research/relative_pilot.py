"""One previously measured natural relationship. Do relative observations help?"""

import hashlib
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from relation_assets import shared
from relation_blocks import collection
from relation_order import shortest
from relative_law import predictions
from relative_wire import BUDGET, DESIGNS, read, tag, write
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_trial import bytecheck

from common import save_json

CONFIG = dict(level=1, gain=12, slope=24.0, profile="active", shift=384)
MODES = ("prior", "single", "frozen", "stack", "tied", "field")


def inspect(pkt, p, public, ids, tok):
    start = clock()
    t = start
    out = {}
    for method, q, calls in predictions(pkt, p, public, MODES):
        y = p["groups"][pkt["g"], q.argmax(axis=1)]
        rows = pkt["sites"]
        active = rows.ravel()
        scores = pkt["scores"]
        valid = p["groups"][pkt["g"]] == ids[:, None]
        assert valid.sum(1).min() == 1
        real = valid.argmax(axis=1)
        ideal = np.take_along_axis(scores, real[rows][:, :, None], axis=-1)[:, :, 0]
        if rows.shape[1] > 1:
            inconsistent = (ideal.min(axis=1) < 0) & (ideal.max(axis=1) > 0)
        else:
            inconsistent = ideal[:, 0] < 0
        out[method] = dict(
            errors=int((y != ids).sum()),
            terminal_errors=int((y[active] != ids[active]).sum()),
            inconsistent=int(inconsistent.sum()),
            calls=calls,
            elapsed_s=clock() - t,
            name=decoded(tok, y[23:27]),
            sites=np.flatnonzero(y != ids).tolist(),
        )
        t = clock()
    return out


def main():
    start = clock()
    m, tok, p, d, _, _, public = shared()
    raw = collection(tok)[0]["dev"][1]
    h = context(m, embeddings(m)[raw.ids])
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    rows = []
    for budget in BUDGET:
        for kind in DESIGNS:
            t = clock()
            w, rate = write(p, g, x, 1792, region=region, budget=budget, kind=kind, **CONFIG)
            bytecheck(dict(rate=rate), 1792)
            wt = tag(w, "field")
            prep = clock() - t
            t = clock()
            pkt = read(wt, p)
            np.testing.assert_array_equal(g, pkt["g"])
            inverse = clock() - t
            out = inspect(pkt, p, public, raw.ids, tok)
            print(
                budget,
                kind,
                rate["sites"],
                out["field"]["inconsistent"],
                *[r["errors"] for r in out.values()],
                out["field"]["name"],
                flush=True,
            )
            rows.append(
                dict(
                    budget=budget,
                    kind=kind,
                    write_s=prep,
                    parse_s=inverse,
                    sha256=hashlib.sha256(wt).hexdigest(),
                    rate=rate,
                    results=out,
                )
            )
    save_json(
        ROOT / "relative-pilot.json",
        dict(
            records=rows,
            config=CONFIG,
            uid=raw.uid,
            n=len(g),
            inverse_errors=int((labels != raw.ids).sum()),
            elapsed_s=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()
