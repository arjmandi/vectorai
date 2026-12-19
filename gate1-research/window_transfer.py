"""Exploratory attribution on already scored joint-context sources, fixed paid information."""

import hashlib
import json
from time import perf_counter as clock

import numpy as np
from window_check import assets
from window_data import ROOT, index, material
from window_encode import Encoder
from window_model import SPAN, features, reconstruct
from window_score import PACKETS, STORE, TOTAL, masks
from window_wire import initial

from common import save_csv, save_json, verify
from grade import weights

DEST = ROOT / "transfer-window"
LAW = ("mean", "point", "frozen", "one", "tied", "stack", "ode", "deep")
CONDITIONS = ("all", "stable", "unstable", "identical", "remote", "untouched")


def sumsq(a):
    return float(np.sum(a * a, dtype=float))


def block_identical(equal):
    agree = np.logical_and.reduceat(equal, np.arange(0, len(equal), SPAN))
    return np.repeat(agree, SPAN)[: len(equal)]


def run_one(i, data, enc, models):
    h, p, nets, _ = models
    s = json.loads((STORE / f"{i:02}.json").read_text())
    inputs = []
    targets = []
    texts = []
    for v in ("original", "edited"):
        lines = material(data, i, v)[0]
        y = enc(lines)
        assert hashlib.sha256(y.tobytes()).hexdigest() == s[v]["target"]
        k = s[v]["chosen"]["ode"]
        r = s[v]["results"][k]
        x, off, c, _, label = initial(
            verify(PACKETS / f"{i:02}" / v / k, r["sha256"]).read_bytes(), p
        )
        inputs.append((x, off, c, label))
        targets.append(y)
        texts.append(lines)
    neighbor = masks(*texts)["neighbor"]
    distant = masks(*texts)["distant"]
    a, b = [features(x, off, c, profile, h) for x, off, c, profile in inputs]
    unchanged = (a == b).all(1) & (inputs[0][0] == inputs[1][0]).all(1)
    entire = block_identical(unchanged)
    # "remote" is a genuine change elsewhere in the same window, with the local input fixed.
    groups = dict(
        all=neighbor,
        stable=neighbor & unchanged,
        unstable=neighbor & ~unchanged,
        identical=neighbor & entire,
        remote=neighbor & unchanged & ~entire,
        untouched=distant,
    )
    assert np.array_equal(groups["stable"] | groups["unstable"], neighbor)
    delta = targets[1] - targets[0]
    shared = inputs[1][0] - inputs[0][0]
    residual = delta - shared
    normal = residual - (residual @ h["basis"]) @ h["basis"].T
    out = dict(groups={}, scores={})
    for key, u in groups.items():
        out["groups"][key] = dict(n=int(u.sum()), energy=sumsq(delta[u]), minimum=sumsq(normal[u]))
    for m in LAW:
        # Same fields and profile as ODE on each version. Untouched model parameters.
        z = [reconstruct(x, off, c, m, label, p, nets[m]) for x, off, c, label in inputs]
        if m == "ode":
            for y, v, xhat in zip(targets, ("original", "edited"), z, strict=True):
                x = s[v]["results"][s[v]["chosen"]["ode"]]
                np.testing.assert_allclose(sumsq(y - xhat), x["sse"], rtol=1.0e-7)
        diff = z[1] - z[0]
        if m in ("mean", "point"):
            assert np.max(np.abs(diff[unchanged]), initial=0) < 2.0e-5
        row = {}
        for key, u in groups.items():
            gain = 2 * float(np.sum(delta[u] * diff[u], dtype=float))
            row[key] = dict(sse=sumsq(delta[u] - diff[u]), response=sumsq(diff[u]), alignment=gain)
        out["scores"][m] = row
    return out


def report():
    raw = [json.loads((DEST / f"{i:02}.json").read_text()) for i in range(TOTAL)]
    w = weights(np.zeros(TOTAL), 125513)
    rows = []
    comps = []
    for key in CONDITIONS:
        n = np.array([r["groups"][key]["n"] for r in raw])
        e = np.array([r["groups"][key]["energy"] for r in raw])
        floor = sum(r["groups"][key]["minimum"] for r in raw)
        ok = (w @ e) > 0
        scores = {}
        for m in LAW:
            a = [r["scores"][m][key] for r in raw]
            sse = np.array([r["sse"] for r in a])
            est = 100 * np.sqrt((w[ok] @ sse) / (w[ok] @ e))
            scores[m] = est
            rows.append(
                dict(
                    group=key,
                    method=m,
                    rows=int(n.sum()),
                    sources=int((n > 0).sum()),
                    energy=e.sum(),
                    sse=sse.sum(),
                    min_sse=floor,
                    rrse=est[0] if ok[0] else "",
                    alignment=sum(r["alignment"] for r in a),
                    response=sum(r["response"] for r in a),
                )
            )
        if not len(scores["ode"]):
            continue
        for scope, against in (
            ("all", [m for m in LAW if m != "ode"]),
            ("baseline", ["mean"]),
            ("single", ["one"]),
            ("stack", ["stack"]),
        ):
            arr = np.array([scores[m] for m in against])
            v = arr.min(0) - scores["ode"]
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            comps.append(
                dict(
                    group=key,
                    scope=scope,
                    method="ode",
                    rival=against[arr[:, 0].argmin()],
                    score=scores["ode"][0],
                    best=arr[:, 0].min(),
                    gain=v[0],
                    lo=lo,
                    hi=hi,
                    empty=int((~ok).sum()),
                )
            )
            if scope == "all":
                print(key, int(n.sum()), comps[-1], flush=True)
    save_csv(ROOT / "window-transfer.csv", rows)
    save_csv(ROOT / "window-transfer-comparisons.csv", comps)


def main():
    encoder = Encoder()
    data = index()
    models = assets()
    t = clock()
    for i in range(TOTAL):
        dest = DEST / f"{i:02}.json"
        if dest.exists():
            continue
        save_json(dest, run_one(i, data, encoder, models))
        print(i + 1, round(clock() - t, 1), flush=True)
    report()


if __name__ == "__main__":
    main()
