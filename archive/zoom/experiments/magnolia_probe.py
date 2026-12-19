"""Do the memory interventions integrate back to the full change in likelihood?"""

from time import perf_counter as clock

import numpy as np

from src.magnolia import batch, quadrature
from src.magnolia_device import Memory
from src.velocity_store import check_seals

from .azalea_inputs import inventory
from .common import write
from .guten_data import require
from .magnolia_inputs import MODEL, build, tokenizer

ORDERS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def direct(net, d, work, seed):
    alpha = np.random.default_rng(seed).uniform(0.05, 1, d.visible.shape)
    base = net.read(d, 0.0)
    full = net.read(d, 1.0)
    mid = net.read(d, alpha)
    delta = np.zeros_like(alpha)
    idx = []
    for i, c in enumerate(work):
        s = c.compact(mid.slope[i, :, None])
        j = int(np.abs(s[:, 0]).argmax())
        idx.append(j)
        delta[i, c.pos[c.word == j]] = 1
    width = 0.002
    center = (
        net.read(d, alpha + width * delta, False) - net.read(d, alpha - width * delta, False)
    ) / (2 * width)
    reference = net.plain(d, alpha, True)
    ll, token, g = net.plain(d, 1.0, True)
    scores = []
    for i, c in enumerate(work):
        a = net.open(*batch([c]))
        solo = net.read(a, 1.0)
        q = mid.slope[i] @ delta[i]
        n = len(c.ids)
        scores.append(
            dict(
                index=c.at,
                source=n,
                question=len(c.question),
                null=base.ll[i],
                full=full.ll[i],
                value=np.max(abs(ll[i] - full.ll[i])),
                tokens=np.max(abs(token[i] - full.token[i])),
                gates=np.max(abs(g[i] - full.slope[i])),
                change=abs(reference[0][i] - mid.ll[i]),
                shifted=np.max(abs(reference[1][i] - mid.token[i])),
                slope=np.max(abs(reference[2][i] - mid.slope[i])),
                score_alone=abs(solo.ll[0] - full.ll[i]),
                slope_alone=np.max(abs(solo.slope[0] - full.slope[i, :n])),
                chosen=idx[i],
                actual=center[i],
                estimated=q,
                error=abs(q - center[i]),
                pad=max(base.pad, mid.pad, full.pad),
                projection=max(base.err, mid.err, full.err),
                norm=max(base.norm, mid.norm, full.norm),
            )
        )
    return scores, base, full


def run(net, work):
    start = clock()
    d = net.open(*batch(work))
    elapsed = clock() - start
    rows, base, full = direct(net, d, work, 81359 + work[0].at)
    ref = (full.ll - base.ll).astype(float)
    obs = {}
    estimates = []
    times = []
    for depth in ORDERS:
        first = clock()
        error = 0.0
        v = np.zeros_like(full.slope, dtype=float)
        variation = np.zeros_like(v)
        for t, w in quadrature(depth):
            r = net.read(d, t)
            error = max(error, r.err)
            require(r.pad == 0 and r.norm < 0.0001)
            v += r.slope.astype(float) * w
            variation += np.abs(r.slope) * w
        cost = clock() - first
        times.append(
            dict(
                first=work[0].at,
                n=len(work),
                order=depth,
                encode=elapsed,
                estimate=cost,
                error=error,
            )
        )
        obs[depth] = (v, variation)
        print(work[0].at, depth, round(cost, 3), float(np.max(abs(v.sum(1) - ref))), flush=True)
    ref_rows = obs[ORDERS[-1]][0]
    for i, c in enumerate(work):
        exact = c.compact(ref_rows[i, :, None])[:, 0]
        for depth, (v, variation) in obs.items():
            value = c.compact(v[i, :, None])[:, 0]
            estimates.append(
                dict(
                    index=c.at,
                    order=depth,
                    change=ref[i],
                    total=v[i].sum(),
                    source=value.sum(),
                    prompt=v[i, : c.pos[0]].sum(),
                    end=v[i, len(c.ids) - 1],
                    absolute=abs(value).sum(),
                    variation=variation[i].sum(),
                    residual=abs(v[i].sum() - ref[i]),
                    l1=abs(value - exact).sum(),
                    peak=abs(value - exact).max(),
                    same=int(value.argmax() == exact.argmax()),
                    sign=np.sum((value > 0) != (exact > 0)),
                    words=len(value),
                )
            )
    return rows, estimates, times


def main():
    check_seals("MAGNOLIA-PLAN", "MAGNOLIA-INPUT-CODE", "MAGNOLIA-INPUTS", "MAGNOLIA-DEVICE")
    meta, r = inventory()
    m = meta[0]
    jobs, _, _ = build(m, r[m["book"]], tokenizer())
    net = Memory.load(MODEL)
    records, estimates, elapsed = [], [], []
    for i in range(0, 24, 6):
        x, y, z = run(net, jobs[i : i + 6])
        records.extend(x)
        estimates.extend(y)
        elapsed.extend(z)
    write("magnolia_probe", records)
    write("magnolia_integrals", estimates)
    write("magnolia_costs", elapsed)
    for k in (
        "value",
        "tokens",
        "gates",
        "change",
        "shifted",
        "slope",
        "score_alone",
        "slope_alone",
        "pad",
        "projection",
        "norm",
        "error",
    ):
        z = max(r[k] for r in records)
        print(k, z)
        require(z <= ({"error": 0.01, "pad": 0}.get(k, 0.0002)))
    for i in range(0, 24, 8):
        require(np.ptp([r["null"] for r in records[i : i + 8]]) < 0.0001)
    print("verified", len(records), len(estimates))


if __name__ == "__main__":
    main()
