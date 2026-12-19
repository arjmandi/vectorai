"""Frozen local-width tests and minimax controls on an implicit path."""

from math import isqrt
from time import perf_counter as clock

import numpy as np

from src.native import extension
from src.strand import conductance, minimum, reflected, unseen

from .common import write
from .stride_full import CAP, EPS, NAMES, check, digest, probes

E = 50
N = 2**E + 1
LARGE = 131072
RADII = np.array([0, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096], "d")
ROUNDS = (8, 17, 26, 32)


def sites(ix, r):
    return 1 + np.minimum(ix, r) + np.minimum(N - 1 - ix, r)


def stats(v):
    return dict(
        mean=v.mean(),
        median=np.median(v),
        p95=np.quantile(v, 0.95),
        p99=np.quantile(v, 0.99),
        maximum=int(v.max()),
    )


def auto(mode):
    cap = CAP if mode < 2 else LARGE
    ix = probes(E, 8192 if mode < 2 else 64)
    op = extension("stride")
    t = clock()
    a = op.generated(N, mode, ix, EPS, cap, False)
    together = clock() - t
    check((np.diff(a[:, :, 0], axis=1) >= 0).all() and (np.diff(a[:, :, 1], axis=1) <= 0).all())
    base = dict(n=N, path=NAMES[mode], requests=len(ix), positions=digest(ix))
    trials = []
    fixed = []
    if mode < 2:
        t = clock()
        f = op.generated(N, mode, ix, RADII, cap, True)
        curve = clock() - t
        check(f[:, :, 6].all() and np.array_equal(f[:, :, 4], sites(ix[:, None], RADII)))
        check((np.diff(f[:, :, 0], axis=1) >= 0).all() and (np.diff(f[:, :, 1], axis=1) <= 0).all())
    for i, eps in enumerate(EPS):
        t = clock()
        single = op.generated(N, mode, ix, EPS[i : i + 1], cap, False)[:, 0]
        seconds = clock() - t
        check(np.array_equal(a[:, i], single))
        lo, hi, mid, err, work, radius, flag = single.T
        check((flag == (err <= eps)).all() and np.array_equal(work, sites(ix, radius)))
        failures = int((flag == 0).sum())
        rec = dict(
            **base,
            tol=eps,
            cap=cap,
            failures=failures,
            **stats(work),
            radius=int(radius.max()),
            max_error=err.max(),
            min_error=err.min(),
            seconds=seconds,
            all_tols=together,
            bracket=digest(single),
        )
        # Given successful first crossing radii, also grant a fixed reader the
        # exact (off-grid) smallest radius at which every such probe succeeded.
        least = int(radius[flag == 1].max(initial=0))
        rec.update(
            fixed_radius=least if flag.any() else "",
            fixed_mean=sites(ix, least).mean() if flag.any() else "",
            fixed_ratio=sites(ix, least).mean() / work.mean() if flag.any() else "",
            listed="",
            listed_mean="",
            listed_ratio="",
        )
        if mode < 2:
            bad = (f[:, :, 3] > eps).sum(0)
            k = np.flatnonzero(bad <= failures)[0]
            rec.update(
                listed=int(RADII[k]),
                listed_mean=f[:, k, 4].mean(),
                listed_ratio=f[:, k, 4].mean() / work.mean(),
            )
            for j, r in enumerate(RADII):
                fixed.append(
                    dict(
                        **base,
                        tol=eps,
                        radius=int(r),
                        failures=int(bad[j]),
                        **stats(f[:, j, 4]),
                        max_error=f[:, j, 3].max(),
                        curve_seconds=curve,
                        bracket=digest(f[:, j]),
                    )
                )
        trials.append(rec)
        print(
            "local",
            base["path"],
            eps,
            round(work.mean(), 3),
            failures,
            round(seconds, 3),
            flush=True,
        )
    return trials, fixed, base, ix, a


def hard(mode, base, ix, a):
    rows, proofs = [], []
    cap = []
    for j in map(int, ix):
        low, high = unseen(N, mode, j, max(j - LARGE, 0), min(j + LARGE, N - 1))
        cap.append((np.nextafter(float(low), -np.inf), np.nextafter(float(high), np.inf)))
    cap = np.array(cap)
    for i, tol in enumerate(EPS):
        t = clock()
        r = np.array([minimum(N, mode, j, tol) for j in ix])
        seconds = clock() - t
        work = sites(ix, r)
        proofs.append(
            dict(
                **base,
                tol=tol,
                **stats(work),
                rmin=r.min(),
                rmax=r.max(),
                center=int(r[np.where(ix == N // 2)[0][0]]),
                cap=LARGE,
                cap_min=cap[:, 0].min(),
                cap_max=cap[:, 1].max(),
                unavoidable=int((r > LARGE).sum()),
                seconds=seconds,
                proof=digest(r, cap),
            )
        )
        check((r[a[:, i, 6] == 1] <= a[a[:, i, 6] == 1, i, 5]).all())
    lo = a[:, -1, 0].copy()
    hi = a[:, -1, 1].copy()
    for multiple in (0, *ROUNDS):
        r = multiple * isqrt(conductance(mode)) if multiple else LARGE
        t = clock()
        bound, work, raw = reflected(N, mode, ix, r)
        seconds = clock() - t
        lo = np.maximum(lo, bound[:, 0])
        hi = np.minimum(hi, bound[:, 1])
        check((lo <= hi).all() and np.array_equal(work, sites(ix, r)))
        for tol in EPS:
            rows.append(
                dict(
                    **base,
                    tol=tol,
                    multiple=multiple,
                    radius=r,
                    visits=2 * r + 1,
                    **stats(work),
                    failures=int((bound[:, 3] > tol).sum()),
                    max_error=bound[:, 3].max(),
                    min_error=bound[:, 3].min(),
                    seconds=seconds,
                    proof=digest(raw, bound),
                )
            )
        print("reflected", base["path"], r, bound[:, 3].max(), round(seconds, 3), flush=True)
    return rows, proofs


def main():
    trials, fixed, rows, proofs = [], [], [], []
    for mode in range(4):
        one, two, base, ix, a = auto(mode)
        trials.extend(one)
        fixed.extend(two)
        if mode >= 2:
            three, four = hard(mode, base, ix, a)
            rows.extend(three)
            proofs.extend(four)
    write("stride_local", trials)
    write("stride_radii", fixed)
    write("stride_green", rows)
    write("stride_limits", proofs)


if __name__ == "__main__":
    main()
