"""Falsifiable direction and integration checks on saved, previously seen sign allocations."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from cavity_law import Cavity, infer
from cavity_wire import PROFILES
from margin_report import shared
from modifier_fit import DEST
from modifier_wire import dictionary, read
from surface_fit import ROOT, checked

from common import save_json, verify


def reciprocal(model):
    q = model.local
    valid = model.valid
    # Stay in the interior. Choose a directed wedge k->i->j with distinct vertices.
    x = 0.8 * q + 0.2 * valid.to(q.dtype) / valid.sum(1)[:, None]
    src, dst = model.src.numpy(), model.dst.numpy()
    a, b = next(
        (k, r)
        for k, (i, j) in enumerate(zip(src, dst, strict=True))
        for r in np.flatnonzero((dst == i) & (src != j))
        if valid[int(i)].sum() >= 2
    )
    row = model.n + a
    col = model.n + int(b)
    prob = model.transfer(x, "rise", 0.5)
    v = prob[row].argsort(descending=True)[:2].tolist()
    d = torch.zeros_like(x[0])
    d[v[0]], d[v[1]] = 1.0, -1.0
    incoming = torch.zeros_like(model.base).index_add_(0, model.dst, x[model.n :])
    count = model.base[src[a]] + incoming[src[a]] - x[model.n + int(model.rev[a])]
    p = prob[row, v]
    r = count[v]
    exact = (
        p[0] * (1 - p[0]) / r[0] + p[1] * (1 - p[1]) / r[1] + p[0] * p[1] * (1 / r[0] + 1 / r[1])
    )
    out = []

    def derivative(receiver, sender, h):
        e = torch.zeros_like(x)
        e[sender] = d

        def value(z):
            return ((model.transfer(z, "rise", 0.5) - z)[receiver] * d).sum()

        return float((value(x + h * e) - value(x - h * e)) / (2 * h))

    for h in (1.0e-5, 1.0e-6):
        out.append(dict(step=h, forward=derivative(row, col, h), reverse=derivative(col, row, h)))
    return dict(
        sender=int(src[b]),
        center=int(src[a]),
        recipient=int(dst[a]),
        slot=v,
        analytic=float(exact),
        numerical=out,
        edges=len(src),
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    bank = dictionary(checked())
    p, public = shared()
    previous = json.loads((ROOT / "modifier-fit.json").read_text())["cases"]
    rows = []
    pairs = []
    for i, version, allocation in ((0, "original", "base"), (1, "markers", "freq8")):
        for cap in (448, 512):
            r = next(t for t in previous if (t["i"], t["version"], t["cap"]) == (i, version, cap))
            sha = r["profiles"][allocation]["files"]["field"]
            path = DEST / f"{i}-{version}-{cap}" / (allocation + "-field")
            pkt, _ = read(verify(path, sha).read_bytes(), p, bank)
            with torch.inference_mode():
                pairs.append(
                    dict(
                        i=i,
                        version=version,
                        cap=cap,
                        digest=sha,
                        **reciprocal(Cavity(pkt, p, public)),
                    )
                )
            for profile in PROFILES:
                t = clock()
                results = []
                ref, _ = infer(pkt, p, public, profile, "field", 64, dtype=torch.float64)
                for steps, typ in ((8, torch.float32), (16, torch.float32), (32, torch.float64)):
                    est, details = infer(pkt, p, public, profile, "field", steps, dtype=typ)
                    diff = est - ref
                    changes = np.flatnonzero(est.argmax(1) != ref.argmax(1))
                    results.append(
                        dict(
                            n=steps,
                            precision=str(typ),
                            relative=float(np.linalg.norm(diff) / np.linalg.norm(ref)),
                            maximum=float(np.abs(diff).max()),
                            changes=changes.tolist(),
                            **details,
                        )
                    )
                rows.append(
                    dict(
                        i=i,
                        cap=cap,
                        version=version,
                        profile=profile,
                        results=results,
                        elapsed_s=clock() - t,
                    )
                )
                print(
                    i,
                    cap,
                    profile,
                    results[0]["relative"],
                    [r["changes"] for r in results],
                    flush=True,
                )
    save_json(
        ROOT / "scope-precision.json",
        dict(
            reciprocal=pairs,
            checks=rows,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
