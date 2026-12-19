"""Paired offsets on exactly the two development inputs used by the geometry audit."""

import json
from time import perf_counter as clock

import numpy as np
import relation_wire
from angular_bias import angular, inputs
from angular_probe import audit
from angular_wire import read, tag, write
from relation_assets import shared
from relation_blocks import collection
from relation_law import posterior
from relation_order import shortest
from relation_trial import names
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings

from common import digest, save_json, verify


def trial(i, cap, bank, doc):
    m, tok, p, d, _, _, public = bank
    h = context(m, embeddings(m)[doc.ids])
    path, folder = names("dev", i, cap)
    receipt = json.loads(path.read_text())
    record = receipt["outcomes"]["field"]
    w = verify(folder / "field", record["sha256"]).read_bytes()
    orig = relation_wire.read(w, p)
    cfg = {k: orig[k] for k in ("level", "gain", "slope", "profile")}
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    rows = []
    for shift in (0, 384, 768):
        start = clock()
        wt, rate = write(p, g, x, cap, region=region, shift=shift, **cfg)
        wt = tag(wt, "field")
        prep = clock() - start
        start = clock()
        pkt = read(wt, p)
        inverse = clock() - start
        np.testing.assert_array_equal(g, pkt["g"])
        if not shift:
            same, _ = relation_wire.write(p, g, x, cap, region=region, **cfg)
            assert wt[32:] == same[32:]
            np.testing.assert_array_equal(
                pkt["log_likelihood"], relation_wire.read(same, p)["log_likelihood"]
            )
        out = {}
        for method in ("field", "stack", "frozen", "tied", "prior"):
            t = clock()
            q, calls = posterior(pkt, p, public, method)
            seconds = clock() - t
            y = p["groups"][g, q.argmax(1)]
            values = audit(pkt, p, q, doc.ids, tok)
            loc = slice(23, 27) if i else slice(971, 972)
            values.update(
                calls=calls,
                run_s=seconds,
                target=decoded(tok, doc.ids[loc]),
                recovered=decoded(tok, y[loc]),
            )
            out[method] = values
        import hashlib

        rows.append(
            dict(
                i=i,
                cap=cap,
                shift=shift,
                config=cfg,
                rate=rate,
                encode_s=prep,
                decode_s=inverse,
                inverse_errors=int((labels != doc.ids).sum()),
                sha256=hashlib.sha256(wt).hexdigest(),
                original=digest(folder / "field"),
                results=out,
            )
        )
        f = out["field"]
        print(
            i,
            shift,
            rate["translated"],
            f["nominal_violations"],
            f["ambiguities"],
            *[z["errors"] for z in out.values()],
            f["recovered"],
            round(prep, 3),
            flush=True,
        )
    return rows


def main():
    start = clock()
    bank = shared()
    docs = collection(bank[1])[0]["dev"]
    results = []
    for i, cap in enumerate((2048, 1792)):
        results.extend(trial(i, cap, bank, docs[i]))
    save_json(ROOT / "angular-trial.json", dict(records=results, elapsed_s=clock() - start))


if __name__ == "__main__":
    main()
