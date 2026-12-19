"""Which continuous observations confuse one rare surname? Development only."""

import hashlib
import json
from time import perf_counter as clock

import numpy as np
from confidence_panel import MODES, RATE
from drop_pilot import capacity
from drop_planes import prepared, responses
from qa_head import norm
from surface_fit import ROOT
from surface_grade import decoded
from surface_map import project
from surface_public import directions
from turn_planes import butterfly
from turn_wire import posterior, read, tag, values, write
from turn_write import DESIGNS, shared

from common import save_json


def review(pkt, p, y, tok, i, mode):
    g = pkt["g"]
    level = pkt["level"]
    cand = p["groups"][g[i]]
    hits = np.where(cand == y[i])[0]
    q, calls = posterior(pkt, p, mode)
    top = p["groups"][g, q.argmax(1)]
    j = q[i].argmax()
    obs = pkt["signs"][i]
    use = np.where(obs != 0)[0]
    expect = values(p, g, level, pkt["gain"])["expected"][i][:, use]
    match = np.all((expect >= 0) == (obs[use] > 0), axis=1)
    valid = p["valid"][g[i]]
    like = pkt["log_likelihood"][i]
    values_at = np.where(valid, p["prior"][g[i]] + like, -np.inf)
    target = {}
    if len(hits):
        a = hits[0]
        target = dict(
            included=True,
            rank=int(1 + np.sum(q[i] > q[i, a])),
            probability=float(q[i, a]),
            true_margins=(obs[use] * expect[a]).tolist(),
            ldiff=float(like[a] - like[j]),
            pdiff=float(p["prior"][g[i], a] - p["prior"][g[i], j]),
            local_rank=int(1 + np.sum(values_at > values_at[a])),
            uniform_rank=int(1 + np.sum((like > like[a]) & valid)),
            local_compatible=bool(match[a]),
        )
    else:
        target = dict(included=False)
    return dict(
        mode=mode,
        calls=calls,
        winner=decoded(tok, cand[j : j + 1]),
        winner_mass=float(q[i, j]),
        conflicting=[decoded(tok, cand[k : k + 1]) for k in np.flatnonzero(match & valid)[:6]],
        compatible=int(np.sum(match & valid)),
        alternatives=int(np.sum(valid)),
        region=int(g[i]),
        sites=int(np.sum(g == g[i])),
        copies=int(np.sum(y == y[i])),
        bits=use.tolist(),
        signs=obs[use].tolist(),
        winner_margins=(obs[use] * expect[j]).tolist(),
        errors=np.flatnonzero(top != y).tolist(),
        **target,
    )


def main():
    model, tok, p, d, _, _ = shared()
    doc, z = prepared(tok)[14]
    i = 69
    assert decoded(tok, doc.ids[i : i + 1]).strip() == "Sanchez"
    g = z["g"]
    h = z["h"]
    rate = capacity(len(h), RATE)
    out = []
    t = clock()
    u, _, _ = project(h, model, p, d)
    record = json.loads((ROOT / "confidence-dev" / "14.json").read_text())
    for variant, mix in [("direct", M) for M in (0.35, 0.7, 1.0)] + [
        ("reblend", M) for M in (0.35, 0.7)
    ]:
        v = norm((1 - mix) * directions(h, p) + mix * (u if variant == "direct" else z["u"]))
        if variant == "direct" and mix == 0.35:
            np.testing.assert_array_equal(v, z["u"])
        x = responses(g, v, d, p)
        for j, (level, gain) in enumerate(DESIGNS):
            w, cost = write(p, g, x, rate, level=level, gain=gain)
            if variant == "direct" and mix == 0.35:
                for name, row in record["records"].items():
                    for key, r in row["outcomes"].items():
                        b = int(key)
                        if b // 2 == j:
                            assert (
                                hashlib.sha256(tag(w, name, bool(b % 2))).hexdigest() == r["sha256"]
                            )
            pkt = read(w, p)
            axis = butterfly(x, level)[:, 0] / (2.0 ** (level / 2))
            idx = np.nonzero(pkt["signs"][i])[0]
            info = [review(pkt, p, doc.ids, tok, i, method) for method in MODES]
            out.append(
                dict(
                    variant=variant,
                    mix=mix,
                    level=level,
                    gain=gain,
                    cost=cost,
                    input=axis[i, idx].tolist(),
                    audit=info,
                )
            )
            r = info[0]
            print(
                mix,
                level,
                gain,
                len(r["errors"]),
                r["winner"],
                r.get("rank"),
                r["compatible"],
                r["conflicting"],
                flush=True,
            )
    save_json(
        ROOT / "confidence-names.json",
        dict(
            uid=doc.uid,
            n=len(h),
            i=i,
            rate=rate,
            truth=decoded(tok, doc.ids[i - 1 : i + 1]),
            audits=out,
            elapsed_s=clock() - t,
        ),
    )


if __name__ == "__main__":
    main()
