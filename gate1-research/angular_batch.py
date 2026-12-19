"""An extra scheduling round is a competing explanation for a better shared measurement."""

import hashlib
import json
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from angular_probe import audit
from angular_wire import BATCHES, read, tag, write
from relation_assets import shared
from relation_blocks import collection
from relation_law import posterior
from relation_order import shortest
from relative_pilot import CONFIG, MODES
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings

from common import save_json


def main():
    start = clock()
    m, tok, p, d, _, _, public = shared()
    raw = collection(tok)[0]["dev"][1]
    h = context(m, embeddings(m)[raw.ids])
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    rows = []
    for div in BATCHES:
        t = clock()
        w, rate = write(p, g, x, 1792, region=region, divisor=div, **CONFIG)
        wt = tag(w, "field")
        prep = clock() - t
        t = clock()
        pkt = read(wt, p)
        np.testing.assert_array_equal(g, pkt["g"])
        inverse = clock() - t
        sha = hashlib.sha256(wt).hexdigest()
        if div == 2:
            trial = json.loads((ROOT / "angular-trial.json").read_text())
            assert sha == trial["records"][4]["sha256"]
        out = {}
        for method in MODES:
            t = clock()
            q, calls = posterior(pkt, p, public, method)
            y = p["groups"][g, q.argmax(1)]
            values = audit(pkt, p, q, raw.ids, tok)
            values.update(calls=calls, elapsed_s=clock() - t, name=decoded(tok, y[23:27]))
            out[method] = values
        batch = (len(g) + div - 1) // div if div else 1
        print(
            div,
            batch,
            out["field"]["ambiguities"],
            out["field"]["nominal_violations"],
            *[r["errors"] for r in out.values()],
            round(prep, 3),
            flush=True,
        )
        rows.append(
            dict(
                divisor=div,
                batch=batch,
                write_s=prep,
                parse_s=inverse,
                sha256=sha,
                rate=rate,
                results=out,
            )
        )
    save_json(
        ROOT / "angular-batch.json",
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
