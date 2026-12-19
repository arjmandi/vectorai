"""Only earlier cased development states. No file contains an input sequence."""

from time import perf_counter as clock

import numpy as np
from angular import MASS, geometry, similarities, survey
from drop_pilot import capacity
from drop_planes import inputs, prepared
from qa_rate import combine
from surface_fit import ROOT
from surface_wire import pack

from common import save_json


def sample(tok, p, d):
    for doc, z in prepared(tok):
        g = z["g"]
        x = similarities(g, z["u"], p, d)
        truth = p["groups"][g] == doc.ids[:, None]
        cap = capacity(len(g), 13)
        _, cost = pack(g, z["x"], p, cap)
        yield g, x, truth, cost["unary"], doc.uid


def record(p, sources, extra, **kw):
    results = []
    for g, x, truth, budget, uid in sources:
        count = min(48 * len(g), budget + 8 * (capacity(len(g), 13 + extra) - capacity(len(g), 13)))
        t = clock()
        bits, q, used = survey(p, g, count, cos=x, **kw)
        write = clock() - t
        ranked = np.argsort(-q, axis=1, kind="stable")
        right = np.take_along_axis(truth, ranked, axis=1)
        rank = 1 + right.argmax(1)
        prob = (q * truth).sum(1) / MASS
        results.append(
            dict(
                uid=uid,
                n=len(g),
                count=count,
                correct=int((rank == 1).sum()),
                pair=int((rank <= 2).sum()),
                four=int((rank <= 4).sum()),
                loss=float(-np.log2(prob).sum()),
                smallest=int(used.min()),
                largest=int(used.max()),
                fit_s=write,
                ones=int(bits.sum()),
            )
        )
    return results


def main():
    tok, p, d = inputs()
    p = combine(p)
    t = clock()
    bank = geometry(p, d)
    p.update(bank)
    store = dict(cost=sum(a.nbytes for a in bank.values()), elapsed_s=clock() - t, entries=[])
    sources = list(sample(tok, p, d))
    probes = [(s, 8, v) for s in (4, 8, 16, 32) for v in ("second", "uncertain", "entropy")]
    probes.extend((s, b, "second") for s in (8, 16) for b in (2, 32))
    for slope, batch, priority in probes:
        kw = dict(slope=slope, batch=batch, priority=priority)
        for diff in (0, 3):
            rows = record(p, sources, diff, **kw)
            data = {
                k: sum(r[k] for r in rows)
                for k in ("correct", "n", "pair", "four", "loss", "fit_s", "count")
            }
            print(
                slope,
                batch,
                priority,
                diff,
                *[round(data[k], 2) for k in ("correct", "pair", "four", "loss", "fit_s")],
                flush=True,
            )
            store["entries"].append(dict(**kw, added=diff, totals=data, rows=rows))
    save_json(ROOT / "angular-pilot.json", store)


if __name__ == "__main__":
    main()
