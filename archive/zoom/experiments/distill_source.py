"""Produce a local teacher on the fitting articles only. Positive and hard negative per request."""

import argparse
import time

import numpy as np

from src.data import CACHE, squad
from src.net import Net

from .common import write

PANELS = ("fit", "spare", "extra", "stress")
HOME = CACHE / "aperture"


def columns(name):
    with np.load(HOME / (name + ".npz")) as f:
        return f["ids"], f["ptr"]


def measure(net, name, batch=32):
    d = squad(name)
    qi, qp = columns(name + "_query")
    di, dp = columns(name + "_doc")
    with np.load(CACHE / f"{name}-rank.npz") as f:
        ids = f["prior"][:, :2]
    ix = np.arange(len(ids))
    true = d.labels
    rival = ids[ix, (ids[:, 0] == true).astype(int)]
    assert np.all(true != rival)
    q = np.repeat(ix, 2)
    doc = np.stack([true, rival], axis=1).ravel()
    nq = np.diff(qp)[q]
    nd = np.minimum(np.diff(dp)[doc], 381 - nq)
    assert np.min(nd) > 0
    ptr = np.r_[0, np.cumsum(nd + 1)]
    values = np.full((ptr[-1], 2), np.nan, dtype="f2")
    order = np.argsort(nq + nd, kind="stable")
    start = time.perf_counter()
    for pos in range(0, len(order), batch):
        chosen = order[pos : pos + batch]
        total = nq[chosen] + nd[chosen] + 3
        k = len(chosen)
        width = (int(total.max()) + 7) // 8 * 8
        data = np.zeros((k, width), "i")
        types = np.zeros_like(data)
        for t, i in enumerate(chosen):
            r = q[i]
            col = doc[i]
            w = nq[i]
            stop = total[t] - 1
            data[t, 0] = 101
            data[t, 1 : w + 1] = qi[qp[r] : qp[r + 1]]
            data[t, w + 1] = 102
            data[t, w + 2 : stop] = di[dp[col] : dp[col] + nd[i]]
            data[t, stop] = 102
            types[t, w + 2 : stop + 1] = 1
        z = net.predict(data, types)
        for t, i in enumerate(chosen):
            values[ptr[i]] = z[t, 0]
            values[ptr[i] + 1 : ptr[i + 1]] = z[t, nq[i] + 2 : total[t] - 1]
        if pos % (batch * 128) == 0:
            print(name, pos, len(order), width, round(time.perf_counter() - start, 1), flush=True)
    elapsed = time.perf_counter() - start
    assert np.isfinite(values).all()
    output = HOME / (name + "_teacher.npz")
    tmp = output.with_suffix(".temporary.npz")
    info = dict(
        name=name,
        pairs=len(q),
        tokens=int(sum(nq + nd + 3)),
        truncated=np.sum(nd < np.diff(dp)[doc]).item(),
        seconds=elapsed,
    )
    np.savez(tmp, **info, ptr=ptr, q=q, doc=doc, logit=values)
    tmp.replace(output)
    print(info, flush=True)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    model = Net("reader")
    report = []
    for panel in PANELS:
        path = HOME / (panel + "_teacher.npz")
        if path.exists():
            with np.load(path) as f:
                report.append(
                    {k: f[k].item() for k in ("name", "pairs", "tokens", "truncated", "seconds")}
                )
        else:
            report.append(measure(model, panel, a.batch))
        write("distill_source", report)
