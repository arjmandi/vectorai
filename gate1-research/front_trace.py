"""Where did a one-update decision beat feedback? Trace the score margin at the same sites."""

import json
from time import perf_counter as clock

import numpy as np
import torch
from cavity_law import Cavity
from cavity_wire import predict, read
from cone_metric import geometry
from drop_planes import inputs
from front_read import SHEET, packed
from modifier_wire import dictionary
from qa_rate import combine
from relation_fit import loaded as weights
from relation_law import model
from relation_order_fit import loaded as order
from schedule_law import strength
from scope_sources import prepare
from surface_fit import ROOT
from surface_grade import decoded
from turn_public import assets

from common import save_json


def scores(flow, q, j, a, b):
    unary, context = flow.terms(q)

    def gap(z):
        return float(z[j, a] - z[j, b])

    like = gap(flow.like)
    prior = gap(flow.p0.clamp_min(1.0e-30).log())
    update = gap(unary)
    attn = gap(context) * strength("full", 0.5)
    prob = float(q[j, a] - q[j, b])
    return dict(
        like=like,
        prior=prior,
        recurrence=update - like - prior,
        attention=attn,
        total=update + attn,
        prob=prob,
    )


def excerpt(tok, raw, est, j):
    j = int(j)
    lo, hi = max(0, j - 4), min(j + 5, len(raw))
    isolate = raw.copy()
    isolate[j] = est[j]
    return dict(
        lo=lo,
        hi=hi,
        truth=decoded(tok, raw[lo:hi])[:65],
        alone=decoded(tok, isolate[lo:hi])[:65],
        observed=decoded(tok, est[lo:hi])[:65],
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    sheet = json.loads(SHEET.read_text())["rows"]
    tok, p, d = inputs()
    p = combine({**p, **assets()})
    p.update(order())
    public = model(d, weights())
    seen, metadata = prepare(tok)
    bank = dictionary(tok)
    focus = []
    count = 0
    for row in sheet:
        i, v, cap = row["i"], row["version"], row["cap"]
        if v != "original":
            continue
        raw = seen["dev"][i][v]
        info = metadata["dev"][i]
        buf = packed(row, "checked", "field")
        key, pkt, _ = read(buf, p, bank)
        count += 1
        g = pkt["g"]
        z = p["groups"][g]
        truth = z == raw[:, None]
        if not truth.any(1).all():
            raise ValueError("Unexpected exclusion")
        _, _, mask, _ = geometry(p, pkt)
        bad = ~(truth & mask).any(1)
        sites = np.arange(len(raw))
        pos = truth.argmax(1)
        prob, _ = predict(key, pkt, p, public)
        pred = prob.argmax(1)
        first = predict(("omit", "full", "single"), pkt, p, public)[0].argmax(1)
        best = z[sites, pred]
        h = np.zeros(len(raw), bool)
        for a, b in info["supports"]:
            h[a:b] = True
        important = bad | ((best != raw) & ((first == pos) | h | (cap == 512)))
        with torch.inference_mode():
            sender = Cavity(pkt, p, public, dtype=torch.float64, policy="omit")
            final = sender.evolve("full", 32)
            for j in np.flatnonzero(important):
                a, b = int(pos[j]), int(pred[j])
                if a == b:
                    b = int(np.argsort(-prob[j], kind="stable")[1])
                trace = dict(
                    local=scores(sender, sender.local, j, a, b),
                    refined=scores(sender, final, j, a, b),
                )
                focus.append(
                    dict(
                        i=i,
                        cap=cap,
                        j=int(j),
                        inside=bool(h[j]),
                        nominal=bool(not bad[j]),
                        alternatives=int(mask[j].sum()),
                        single_correct=bool(first[j] == a),
                        field_correct=bool(pred[j] == a),
                        fine_correct=bool(int(final[j].argmax()) == a),
                        members=int((g == g[j]).sum()),
                        context=excerpt(tok, raw, best, j),
                        **trace,
                    )
                )
        print(i, cap, len(focus), flush=True)
    save_json(ROOT / "front-trace.json", dict(records=count, seconds=clock() - start, focus=focus))


if __name__ == "__main__":
    main()
