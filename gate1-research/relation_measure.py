"""One source and cap, varying order cost and the strength of the continuous inverse."""

import numpy as np
from relation_blocks import collection
from relation_error import details
from relation_fit import loaded
from relation_law import model, posterior
from relation_order_fit import loaded as order_model
from relation_write import prepare
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_write import shared

from common import save_json


def main():
    m, tok, p, d, _, _ = shared()
    doc = collection(tok)[0]["dev"][0]
    h = context(m, embeddings(m)[doc.ids])
    public = model(d, loaded())
    ordered = {**p, **order_model()}
    logs = []
    for roll, mix in [(False, 0.70), (True, 0.70), (True, 0.85), (True, 0.95)]:
        pp = ordered if roll else p
        prior = prepare(h, m, pp, d, 2048, blend=mix)
        for w, c, pkt in prior["candidates"]:
            ref = pp["groups"][pkt["g"]]
            audit = details(doc, tok, w, pp, (62, 68))["summary"]
            results = {}
            for method in ("row", "once", "prior", "single", "stack", "field"):
                q, calls = posterior(pkt, pp, public, method)
                y = ref[np.arange(len(h)), q.argmax(1)]
                right = y == doc.ids
                mass = (q * (ref == doc.ids[:, None])).sum(1)
                item = dict(
                    calls=calls,
                    correct=int(right.sum()),
                    nll=float(-np.log(np.maximum(1.0e-30, mass)).mean()),
                    publisher=decoded(tok, y[62:68]),
                    errors=np.flatnonzero(~right).tolist(),
                )
                results[method] = item
            row = dict(
                order=roll,
                mix=mix,
                level=pkt["level"],
                gain=pkt["gain"],
                rate=c,
                audit=audit,
                results=results,
            )
            logs.append(row)
            print(
                roll,
                mix,
                pkt["level"],
                pkt["gain"],
                c["regions"],
                c["signs"],
                audit["wrong_sign"],
                audit["all_tied"],
                *[r["correct"] for r in results.values()],
                results["field"]["publisher"],
                flush=True,
            )
    save_json(ROOT / "relation-measure.json", logs)


if __name__ == "__main__":
    main()
