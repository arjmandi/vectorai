"""What makes the greedy two-candidate comparison fail? Use public centers as a diagnostic only."""

from collections import Counter

import numpy as np
from angular import MASS, PROB, geometry, similarities, survey
from drop_pilot import capacity
from drop_planes import angles, calibrate, inputs, prepared, responses
from qa_rate import combine
from surface_field import local
from surface_fit import ROOT
from surface_grade import decoded
from surface_wire import pack, unpack

from common import save_json


def measure(p, g, x, truth, count, expected):
    audit = Counter()

    def trace(i, a, b, q, positive, bits):
        v = np.arange(len(a))
        target = truth[i]
        chosen = (target == a) | (target == b)
        prob = positive[v, target]
        noisy = (expected[i, a] >= expected[i, b]) != bits
        audit.update(
            steps=len(a),
            contains=int(chosen.sum()),
            noisy=int(noisy.sum()),
            wrong_target=int((noisy & chosen).sum()),
            weak=int((np.abs(prob - PROB // 2) < PROB / 4).sum()),
        )
        initial = 1.0 * (q[i, a] + q[i, b]) / MASS
        expected_pos = np.einsum("ni,ni->n", q[i], positive) / (MASS * PROB)
        audit.update(
            total_top_mass=float(initial.sum()),
            unbalanced=int((np.abs(expected_pos - 0.5) > 0.25).sum()),
        )

    _, q, used = survey(p, g, count, cos=x, slope=32, priority="uncertain", trace=trace)
    hit = q.argmax(1) == truth
    return dict(audit, correct=int(hit.sum()), lost=int((~hit).sum()), max_steps=int(used.max()))


def probe(p, pp, z, d, doc, b, tok):
    g = z["g"]
    actual = similarities(g, z["u"], p, d)
    expected = similarities(g, d[doc.ids], p, d)
    truth = p["groups"][g] == doc.ids[:, None]
    assert truth.any(1).all()
    cap = capacity(len(g), b)
    slope = 12.0 if b == 13 else 6.0

    def decode(h, p, s):
        w, c = pack(g, h, p, cap, slope=s)
        r = unpack(w, p)
        score = local(p, g, r["signs"], s)
        pred = score.argmax(1)
        return p["groups"][g, pred], c["unary"]

    old, count = decode(z["x"], p, 6.0)
    now, c = decode(responses(g, z["u"], d, pp), pp, slope)
    ideal, _ = decode(responses(g, d[doc.ids], d, pp), pp, slope)
    assert c == count
    repeated = np.sum(doc.ids[None, :] == doc.ids[:, None], axis=1) > 1
    copies = ((doc.ids[:, None] == now[None, :]) & (now[None, :] == doc.ids[None, :])).any(1)
    right = now == doc.ids
    before = old == doc.ids
    same = np.argmax(truth, axis=1)

    def example(j):
        return dict(
            i=int(j),
            target=decoded(tok, doc.ids[j : j + 1]),
            old=decoded(tok, old[j : j + 1]),
            current=decoded(tok, now[j : j + 1]),
            recurs=bool(repeated[j]),
        )

    keys = dict(gained=right & ~before, lost=~right & before, miss=~right)
    return dict(
        n=len(g),
        budget=count,
        actual=measure(p, g, actual, same, count, expected),
        center=measure(p, g, expected, same, count, expected),
        calibrated=dict(
            correct=int(right.sum()),
            repeated=int(repeated.sum()),
            error_repeat=int((~right & repeated).sum()),
            correct_copy=int((~right & copies).sum()),
            ideal=int(np.sum(ideal == doc.ids)),
            **{k: int(v.sum()) for k, v in keys.items()},
        ),
        examples={k: [example(j) for j in np.flatnonzero(v)[:2]] for k, v in keys.items()},
    )


def main():
    tok, p, d = inputs()
    cases = prepared(tok)
    pp = calibrate(angles(p, d, 1.0), 6.0)
    p = combine(p)
    p.update(geometry(p, d))
    results = {}
    for b in (13, 16):
        rows = [dict(uid=doc.uid, **probe(p, pp, z, d, doc, b, tok)) for doc, z in cases]
        totals = {}
        for key in ("actual", "center", "calibrated"):
            counts = Counter()
            for r in rows:
                counts.update(r[key])
            if "max_steps" in counts:
                counts["max_steps"] = max(r[key]["max_steps"] for r in rows)
            totals[key] = dict(counts)
        print(b, totals, flush=True)
        results[str(b)] = dict(rows=rows, totals=totals)
    save_json(ROOT / "angular-diagnostic.json", results)


if __name__ == "__main__":
    main()
