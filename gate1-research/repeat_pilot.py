"""On development, do repeated positions supply independent evidence?"""

from collections import Counter
from time import perf_counter as clock

import numpy as np
from drop_pilot import capacity
from drop_planes import angles, calibrate, inputs, prepared, responses
from qa_rate import schedule
from repeat_law import Repeat
from surface_field import local
from surface_fit import ROOT
from surface_grade import decoded
from surface_wire import pack, unpack

from common import save_json


def restricted(g, p, keep):
    n = len(g)
    seq = np.arange(n)
    q = {k: p[k][g] for k in ("prop", "hist", "valid")}
    if keep < 48:
        random = np.random.Generator(np.random.PCG64(910438))
        order = np.argsort(random.random((n, 48)), axis=1)
        idx = seq[:, None], order[:, keep:]
        table = q["prop"].transpose(0, 2, 1)
        table[idx] = 128
    return q


def planes(p, g, x, cap, keep):
    wire, cost = pack(g, x, p, cap)
    num = cost["unary"]
    q = restricted(g, p, keep)
    idx = np.arange(len(g))
    s, b = schedule("active", idx, q, num, positive=x >= 0)
    replay, _ = schedule("active", idx, q, num, bits=b)
    assert np.array_equal(replay, s)
    if keep == 48:
        np.testing.assert_array_equal(unpack(wire, p)["signs"], s)
    return s


def inputs_for(p, d, cases, b, keep, slope):
    data = []
    for doc, z in cases:
        g = z["g"]
        x = responses(g, z["u"], d, p)
        s = planes(p, g, x, capacity(len(g), b), keep)
        likelihood = local(p, g, s, slope) - p["prior"][g]
        data.append((doc, g, likelihood))
    return data


def diagnose(p, tok, data, alpha, modes):
    rows = []
    for doc, g, ll in data:
        t = clock()
        f = Repeat(g, p, ll, alpha, dtype="f4")
        dur = clock() - t
        row = dict(
            uid=doc.uid,
            n=len(g),
            edges=len(f.src),
            sizes=dict(Counter(map(len, f.cliques))),
            init_s=dur,
            methods={},
        )
        correct = None
        for mode in modes:
            t = clock()
            pred = f.predict(mode)
            read = clock() - t
            y = p["groups"][g, pred.argmax(1)]
            ok = y == doc.ids
            if correct is None:
                correct = ok
            stats = row["methods"][mode] = dict(
                right=int(ok.sum()),
                gained=int((ok & ~correct).sum()),
                lost=int((correct & ~ok).sum()),
                read_s=read,
            )
            if mode == "field":
                stats["examples"] = [
                    dict(
                        i=int(i),
                        target=decoded(tok, doc.ids[i : i + 1]),
                        pred=decoded(tok, y[i : i + 1]),
                        correct=bool(ok[i]),
                    )
                    for i in np.flatnonzero(ok != correct)[:2]
                ]
        rows.append(row)
    totals = {
        k: {m: sum(r["methods"][k][m] for r in rows) for m in ("right", "gained", "lost", "read_s")}
        for k in modes
    }
    print(alpha, *(totals[k]["right"] for k in modes), flush=True)
    return dict(alpha=alpha, totals=totals, rows=rows)


def main():
    tok, p, d = inputs()
    cases = prepared(tok)
    bank = calibrate(angles(p, d, 1.0), 6.0)
    results = []
    for n in (48, 32, 16):
        for rate in (13, 12):
            print(n, rate, flush=True)
            data = inputs_for(bank, d, cases, rate, n, 12.0)
            grid = [
                diagnose(bank, tok, data, a, ("row", "once", "fast", "exact"))
                for a in (0.25, 1.0, 4.0, 16.0, 64.0)
            ]
            best = max(grid, key=lambda r: r["totals"]["fast"]["right"])["alpha"]
            records = diagnose(
                bank,
                tok,
                data,
                best,
                ("row", "once", "fast", "direct", "damped", "exact", "euler", "field"),
            )
            results.append(dict(rate=rate, keep=n, grid=grid, run=records))
    save_json(ROOT / "repeat-pilot.json", results)


if __name__ == "__main__":
    main()
