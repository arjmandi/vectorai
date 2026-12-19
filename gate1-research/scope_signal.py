"""Identify the term behind each missed adverb in the development policy."""

import json

import numpy as np
import torch
from counter_reader import compatible, probability
from margin_report import shared
from polarity_wire import marker, read
from relation_law import Flow
from scope_pilot import DEST, MODES
from scope_sources import prepare
from surface_fit import ROOT, checked

from common import save_json, verify


def probe(j, raw, pkt, p, public, tok, neg):
    model = Flow(pkt, p, public, dtype=torch.float64)
    ids = model.rows[j].numpy()
    agree = compatible(p, pkt)[j]
    local = model.local
    target = raw[j]
    q = {}
    with torch.inference_mode():
        for key in MODES:
            q[key] = probability(pkt, p, public, key)[0][j]
        desired = int(np.flatnonzero(ids == target)[0])
        rival = int(q["field"].argmax())

        def gap(a):
            return float(a[j, desired] - a[j, rival])

        def word(y):
            return tok.decode([int(y)], skip_special_tokens=False)

        visits = (pkt["g"] == pkt["g"][j]).sum()
        terms = dict(
            local=gap(local.log()),
            likelihood=gap(model.like),
            frequency=gap(model.p0.log()),
            context=gap(model.message(local)) * model.weight,
            count=gap(model.prior(local).log()),
            combined=gap(model.target(local).log()),
        )
        return dict(
            j=j,
            truth=word(target),
            rival=word(ids[rival]),
            same_class=bool(neg[target] == neg[ids[rival]]),
            signs=int((pkt["signs"][j] != 0).sum()),
            compatible=int(agree.sum()),
            true_fits=bool(agree[desired]),
            rival_fits=bool(agree[rival]),
            visits=int(visits),
            terms=terms,
            output={k: word(ids[t.argmax()]) for k, t in q.items()},
            expected={k: float(t[desired]) for k, t in q.items()},
        )


def main():
    torch.set_num_threads(1)
    tok = checked()
    neg = marker(tok)
    data, spec = prepare(tok)
    p, public = shared()
    records = json.loads((ROOT / "scope-dev-writes.json").read_text())["cases"]
    out = []
    for rec in records:
        i, v, c = rec["i"], rec["version"], rec["cap"]
        if c != 448 or i not in (0, 1):
            continue
        doc = data["dev"][i][v]
        info = spec["dev"][i]
        j = info["spans"]["adv"][0][0]
        dest = DEST / f"{i}-{v}-{c}"
        for kind in ("standard", "polarity"):
            w = verify(dest / (kind + "-field"), rec["files"][kind]["field"]).read_bytes()
            pkt, _ = read(w, p, neg)
            result = probe(j, doc, pkt, p, public, tok, neg)
            if result["truth"] != result["rival"]:
                print(
                    i,
                    v,
                    kind,
                    result["truth"],
                    result["rival"],
                    result["signs"],
                    result["output"],
                    flush=True,
                )
            out.append(dict(i=i, version=v, kind=kind, **result))
    save_json(ROOT / "scope-signal.json", out)


if __name__ == "__main__":
    main()
