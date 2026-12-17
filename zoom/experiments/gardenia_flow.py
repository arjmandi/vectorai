"""Independent active-set enumeration and planted problems with known projections."""

import csv
from time import perf_counter as clock

import numpy as np

from src.gardenia_flow import Intervals, solve
from src.guten import check
from src.velocity_store import ROOT, check_seals


def explicit(a, y, r, beta):
    # All support sets including the empty support. Each face tested with both budget states.
    q = a.T @ a + np.eye(len(y)) * beta
    b = a.T @ y + beta * r
    best = np.zeros(len(y))
    minimum = 0.0
    for mask in range(1, 1 << len(y)):
        s = np.flatnonzero([mask >> j & 1 for j in range(len(y))])
        m = q[np.ix_(s, s)]
        rhs = b[s]
        kkt = np.block([[m, np.ones((len(s), 1))], [np.ones((1, len(s))), np.zeros((1, 1))]])
        for v in (np.linalg.solve(m, rhs), np.linalg.solve(kkt, np.r_[rhs, 1.0])[:-1]):
            if v.min() >= -1.0e-10 and v.sum() <= 1.0 + 1.0e-10:
                z = np.zeros(len(y))
                z[s] = v
                cost = 0.5 * z @ q @ z - b @ z
                if cost < minimum:
                    minimum = cost
                    best = z
    return best


def norm(v):
    return float(v @ v)


def small():
    rng = np.random.default_rng(67903)
    rows = []
    for w in range(1, 4):
        pairs = [(i, j) for i in range(w) for j in range(i + 1, w + 1)]
        pairs.append((10**12, 10**12 + 1))
        f = Intervals.make(rng.permutation(pairs))
        lft, rgt = f.pairs.T
        a = ((lft[:, None] <= lft) & (rgt[:, None] >= rgt)).astype("d")
        n = len(a)
        for beta in (0.0, 0.5, 4.0):
            for mode in ("coherent", "zero", "constant", "noisy", "independent", "signed"):
                results = []
                for _ in range(12):
                    p = rng.dirichlet(np.ones(n + 1))[:-1]
                    t = a @ p
                    if mode == "coherent":
                        y = t
                        r = p
                    elif mode == "zero":
                        y = np.zeros(n)
                        r = y
                    elif mode == "constant":
                        y = np.full(n, rng.random())
                        r = y
                    elif mode == "noisy":
                        y = np.clip(t + rng.normal(0, 0.1, n), 0, 1)
                        r = np.clip(p + rng.normal(0, 0.1, n), 0, 1)
                    elif mode == "signed":
                        y = rng.normal(0, 1, n)
                        r = rng.normal(0, 1, n)
                    else:
                        y = rng.random(n)
                        r = rng.random(n)
                    ref = explicit(a, y, r, beta)
                    z = solve(f, y, r, beta, tol=1.0e-12)
                    delta = z.p - ref
                    check(z.gap <= 1.0e-12 and max(abs(delta)) < 1.0e-6)
                    check(norm(a @ delta) + beta * norm(delta) <= z.gap + 1.0e-12)
                    before = norm(y - t) + beta * norm(r - p)
                    after = norm(z.u - t) + beta * norm(z.p - p)
                    slack = before - after - 2 * z.objective + 2 * z.gap
                    check(slack >= -1.0e-10)
                    results.append(
                        (
                            max(abs(delta)),
                            z.gap,
                            z.steps,
                            z.faces,
                            slack,
                            before,
                            after,
                            norm(y - t),
                            norm(z.u - t),
                            norm(r - p),
                            norm(z.p - p),
                        )
                    )
                err, gap, count, faces, slack, before, after, old, new, start, end = np.array(
                    results
                ).T
                rows.append(
                    dict(
                        width=w,
                        intervals=n,
                        beta=beta,
                        mode=mode,
                        trials=len(results),
                        error=err.max(),
                        gap=gap.max(),
                        steps=int(count.max()),
                        faces=int(faces.max()),
                        slack=slack.min(),
                        raw=before.sum(),
                        projected=after.sum(),
                        old_cdf=old.sum(),
                        new_cdf=new.sum(),
                        old_mass=start.sum(),
                        new_mass=end.sum(),
                        worse_cdf=int((new > old + 1.0e-10).sum()),
                        worse_mass=int((end > start + 1.0e-10).sum()),
                    )
                )
        print(w, n, len(rows), flush=True)
    return rows


def large():
    rng = np.random.default_rng(24502)
    rows = []
    for n in (48, 512, 8192, 40000):
        x = np.arange(n, dtype="i8") + 10**15
        pairs = np.vstack(
            [np.column_stack([x[: n - d + 1], x[: n - d + 1] + d]) for d in (1, 2, 3)]
        )
        t = clock()
        f = Intervals.make(pairs)
        prep = clock() - t
        m = len(pairs)
        for beta in (0.0, 1.0):
            active = rng.choice(np.arange(m), size=32, replace=False)
            planted = np.zeros(m)
            planted[active] = rng.dirichlet(np.full(32, 3.0))
            t = clock()
            u = f.cdf(planted)
            forward = clock() - t
            # A perturbation whose image under A^T is the constant outward normal.
            # Inverse-transpose of 1 in an ideal of triples. Construct it by reverse incidence.
            h = np.ones(m + 1)
            for k, sign in ((f.left, -1), (f.right, -1), (f.both, 1)):
                h += sign * np.bincount(k, minlength=m + 1)
            h = h[:-1]
            check(np.max(abs(f.transpose(h) - 1)) == 0.0)
            y = u + 0.01 * h
            for face in (0, 96):
                t = clock()
                result = solve(f, y, planted, beta, face_limit=face)
                elapsed = clock() - t
                delta = np.linalg.norm(result.p - planted)
                check(result.gap <= 1.0e-10 and delta <= result.bound(beta) + 1.0e-10)
                rows.append(
                    dict(
                        cells=n,
                        intervals=m,
                        active=len(active),
                        beta=beta,
                        face=face,
                        setup=prep,
                        forward=forward,
                        solve=elapsed,
                        steps=result.steps,
                        corrections=result.faces,
                        gap=result.gap,
                        certificate=result.bound(beta),
                        mass_error=delta,
                        cdf_error=np.linalg.norm(result.u - u),
                        raw_error=np.linalg.norm(y - u),
                        coordinates=sum(
                            v.nbytes for v in (pairs, f.left, f.right, f.both, *f.blocks)
                        ),
                    )
                )
                print(n, m, beta, face, round(elapsed, 4), result.steps, result.gap, flush=True)
    return rows


if __name__ == "__main__":
    check_seals("GARDENIA-PLAN", "GARDENIA-FLOW-PLAN", "GARDENIA-FLOW-CODE")
    for tag, data in (("face", small()), ("scale", large())):
        with (ROOT / "results" / f"gardenia_{tag}.csv").open("w", newline="") as s:
            w = csv.DictWriter(s, fieldnames=data[0].keys())
            w.writeheader()
            w.writerows(data)
