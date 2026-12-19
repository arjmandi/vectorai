"""Cross-context development and accuracy of the coupled field."""

from time import perf_counter as clock

import numpy as np
from window_basis import frame
from window_data import ROOT, index, material
from window_encode import load
from window_fit import fields, prior
from window_head import infer
from window_model import attend, features, flow, reconstruct, run, windows
from window_pilot import evaluate
from window_train import deployed
from window_wire import METHODS, PROFILES, fit, initial, reduce_events

from common import save_json


def probe(a, net):
    x, mask = windows(a[:12])
    p = {k: v.astype(float) for k, v in net.items()}
    h = np.tanh(x.astype(float) @ p["init"] + p["initb"])
    rng = np.random.default_rng(76334)
    u = np.zeros_like(h)
    u[0, 0] = rng.normal(size=h.shape[-1])
    u /= np.linalg.norm(u)

    def f(x):
        return flow(x, h, mask, p)

    def df(d, t):
        return (f(h + t * d) - f(h - t * d)) / (2 * t)

    v = df(u, 1.0e-4)
    check = df(u, 5.0e-5)
    b = v.copy()
    b[:, 0] = 0
    b /= np.linalg.norm(b)
    nxt = h + 0.25 * f(h)
    weights = attend(h, "l0_", p, mask)[0]
    delta = attend(nxt, "l0_", p, mask)[0] - weights
    return dict(
        cross=float(np.sum(v * b)),
        reverse=float(np.sum(df(b, 1.0e-4) * u)),
        step_error=float(np.linalg.norm(check - v)),
        attention_change=float(np.linalg.norm(delta)),
    )


def comparison(z, ref, h):
    f, w = infer(z, h)
    fr, wr = infer(ref, h)
    return dict(
        relative=float(np.linalg.norm(z - ref) / np.linalg.norm(ref)),
        facts=int((f != fr).any(1).sum()),
        clauses=int((w != wr).any(1).sum()),
    )


def main():
    data = index()
    p = prior()
    h = frame()
    p.update(center=h["center"], basis=h["basis"])
    out = {}
    for v in ("original", "edited"):
        lines, off, q, pairs = material(data, "dev", v)
        y, _ = load("dev", v)
        f = fields(y, h)
        pre = reduce_events(f, off, p)
        for profile in PROFILES:
            blob, _ = fit(y, f, off, p, 2048, profile, pre)
            x, off, conf, _, profile = initial(blob, p)
            for m in (*METHODS, "disable", "fixed"):
                mode = "ode" if m in ("disable", "fixed") else m
                net = deployed(mode)
                start = clock()
                z = reconstruct(
                    x, off, conf, mode, profile, p, net, disable=m == "disable", freeze=m == "fixed"
                )
                duration = clock() - start
                stats = evaluate(y, z, h, lines, q, pairs)
                if m == "ode":
                    a = features(x, off, conf, profile, p)
                    ref = run(
                        a.astype("f8"),
                        {k: v.astype(float) for k, v in net.items()},
                        "ode",
                        steps=32,
                    )
                    ref = x + ref @ p["basis"].T
                    stats.update(comparison(z, ref, h), probe=probe(a, net))
                out[v + "_" + profile + "_" + m] = dict(**stats, seconds=duration)
                print(
                    v,
                    profile,
                    m,
                    round(stats["rrse"], 4),
                    stats["benchmark"]["strict"],
                    stats["paired"]["strict"],
                    stats["words"],
                    stats.get("relative", ""),
                    flush=True,
                )
        save_json(ROOT / "window-audit.json", out)


if __name__ == "__main__":
    main()
