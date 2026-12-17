"""Actual twelve-layer finite differences and a physical removal check."""

import sys

import mlx.core as mx
import numpy as np

from src.net import Net
from src.rowan import channels, check, response, retain
from src.rowan_data import Source
from src.rowan_field import full, reference, shortened
from src.velocity_store import check_seals

from .common import write


def audit(net, bank, ix, seed):
    rng = np.random.default_rng(seed)
    pack = bank.batch(ix)
    value, y, attention, g = reference(net, pack)
    ordinary = net.predict(pack.ids, pack.types)
    z = response(y, pack.doc)[0]
    h = channels(g, attention, pack.doc)
    keep = retain(h[:, :, 0], pack.doc, 0.5)
    removed = pack.doc & ~keep
    stamp = pack.valid & ~removed
    gate = -1.0e4 * removed.astype("f")
    too = full(net, pack, gate)
    direct = shortened(net, pack, keep)
    visible = np.abs(too - direct)
    fixed = np.abs(y - ordinary)
    gauge = np.abs(g.sum(2))
    projected = pack.choose(direct, keep)
    restored = pack.choose(too, keep)
    same = np.all(projected[:, 1:3] == restored[:, 1:3], axis=1)
    gradient = g.astype(float)
    direction = (rng.choice([-1.0, 1.0], size=g.shape) * pack.doc[:, None, :]) * 0.25
    predicted = (gradient * direction).sum((1, 2))
    h = 0.02 if net.dtype == mx.float32 else 0.25

    def secant(t):
        plus = reference(net, pack, t * direction, False)[1]
        minus = reference(net, pack, -t * direction, False)[1]
        return (response(plus, pack.doc)[0] - response(minus, pack.doc)[0]) / (2 * t)

    approx = secant(h)
    close = secant(0.5 * h)
    for k, i in enumerate(ix):
        drift = visible[k, stamp[k]]
        r = dict(
            pair=int(i),
            precision="float" if net.dtype == mx.float32 else "half",
            positions=pack.bill[k],
            passage=pack.length[k],
            kept=keep[k].sum(),
            agreement=int(same[k]),
            ordinary=fixed[k, pack.valid[k]].max(),
            removed=drift.max(),
            score=abs(z[k] - float(value[k])),
            gauge=gauge[k].max(),
            predicted=predicted[k],
            finite=approx[k],
            finer=close[k],
            error=abs(predicted[k] - approx[k]),
            extrapolated=abs(predicted[k] - (4 * close[k] - approx[k]) / 3),
        )
        check(all(np.isfinite(v) for key, v in r.items() if key != "precision"))
        yield r


def run(device):
    check_seals("ROWAN-PLAN", "ROWAN-CORE", "ROWAN-FIELD", "ROWAN-AUDIT-CODE")
    if device == "cpu":
        mx.set_default_device(mx.cpu)
    else:
        check(device == "gpu")
    pilot = Source.make("pilot")
    rows = []
    for dtype in (mx.float32,) if device == "cpu" else (mx.float32, mx.float16):
        net = Net("reader", dtype)
        r = []
        for j, ix in enumerate(pilot.order(4)):
            r.extend(audit(net, pilot, ix, j + 27711))
            if device == "cpu" and j >= 1:
                break
        for k in ("ordinary", "removed", "score", "gauge", "error", "extrapolated"):
            print(dtype, k, max(v[k] for v in r), np.mean([v[k] for v in r]), flush=True)
        if dtype == mx.float32:
            check(max(v["gauge"] for v in r) < 0.001 and max(v["score"] for v in r) < 0.001)
            check(max(max(v["ordinary"], v["removed"]) for v in r) < 0.005)
            check(max(v["error"] for v in r) < 0.02)
        rows += r
    write("rowan_audit_" + device, rows)


if __name__ == "__main__":
    run(sys.argv[1])
