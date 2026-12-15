"""Escalate only ambiguous threshold crossings. Include direct continuous-time controls."""

import time

import numpy as np

from src.clock_field import (
    HALF,
    certified,
    convex_events,
    moment_bounds,
    moment_events,
    reference,
    uniform,
)
from src.data import OUT

from .common import write
from .scidata import load


def main():
    s = load("test")
    rho = np.array([min(1.0, len(t.split()) / 65) for r in s for t in r["sentences"]])
    rng = np.random.default_rng(7634)
    rng.random(40000)
    rng.permutation(rho)
    exact = reference(rho)
    near = exact + rng.uniform(-0.002, 0.002, size=len(rho))
    free = rng.uniform(HALF / 2, HALF, len(rho))
    assert np.sum((uniform(rho, 1) >= near) != (exact >= near)) == 28964
    start = time.perf_counter()
    moments = moment_bounds()
    dt = time.perf_counter() - start
    print("construction", dt, flush=True)
    np.save(OUT / "moments.npy", moments)
    continuous = rng.random(200000)
    continuous_exact = reference(continuous)
    off = rng.choice([-1.0, 1.0], size=len(continuous)) * 10.0 ** rng.uniform(
        -9, -1, len(continuous)
    )
    totals = []
    for name, r, tr, req in [
        ("ordinary", rho, exact, free),
        ("close", rho, exact, near),
        ("continuous_stress", continuous, continuous_exact, continuous_exact + off),
    ]:
        expected = np.where(req >= tr, 1, -1)
        methods = [
            ("convex", lambda r, t: convex_events(r, t, 12)),
            ("series", lambda r, t: moment_events(r, t, moments)),
        ]
        if name != "continuous_stress":
            methods.insert(0, ("monotone", lambda r, t: certified(r, t, 12)))
        for tag, fn in methods:
            tt = []
            for _ in range(7):
                start = time.perf_counter()
                dec, work = fn(r, req)
                tt.append(time.perf_counter() - start)
            bad = ((dec != 0) & (dec != expected)).sum()
            assert bad == 0
            totals.append(
                dict(
                    panel=name,
                    method=tag,
                    n=len(r),
                    unresolved=(dec == 0).sum(),
                    errors=bad,
                    mean=work.mean(),
                    p95=np.quantile(work, 0.95),
                    peak=work.max(),
                    median_s=np.median(tt),
                    setup_s=dt if tag == "series" else 0,
                    coeff_bytes=moments.nbytes if tag == "series" else 0,
                )
            )
        for label in ["direct32", "memoized", "nodes9", "nodes129"]:
            if label == "memoized" and name == "continuous_stress":
                continue
            vals = []
            for _ in range(5):
                start = time.perf_counter()
                if label == "memoized":
                    v, index = np.unique(r, return_inverse=True)
                    est = reference(v)[index]
                    m = 32 * len(v) / len(r)
                elif label == "direct32":
                    est = reference(r)
                    m = 32
                else:
                    m = int(label[5:])
                    est = uniform(r, m - 1)
                dec = np.where(req >= est, 1, -1)
                vals.append(time.perf_counter() - start)
            totals.append(
                dict(
                    panel=name,
                    method=label,
                    n=len(r),
                    unresolved=0,
                    errors=(dec != expected).sum(),
                    mean=m,
                    p95="",
                    peak="",
                    median_s=np.median(vals),
                    setup_s=0,
                    coeff_bytes=0,
                )
            )
        print(name, totals[-1], flush=True)
    write("field_refinement", totals)


if __name__ == "__main__":
    main()
