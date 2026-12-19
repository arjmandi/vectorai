"""Independent, all-position check of a procedural path with bounded storage."""

import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.data import CACHE, RESULTS
from src.feather import solve
from src.native import extension

from .common import write

EPS = np.array([1e-2, 1e-6, 1e-10, 1e-12])
CAP = 4096
NAMES = ("mixed", "strong", "long", "extreme")
SIZES = (12, 16, 20, 24, 30, 32, 36)
# See the rounding analysis for modes 0 and 1. This is intentionally conservative.
ALLOWANCE = 1e-11


def check(ok):
    if not ok:
        raise ValueError("Invalid all-site comparison")


def probes(e, count=8192):
    n = 2**e + 1
    if n <= count:
        return np.arange(n, dtype="i8")
    check(count >= 9)
    rng = np.random.Generator(np.random.PCG64(7424 + e))
    return np.sort(
        np.r_[
            0,
            1,
            2,
            n // 2 - 1,
            n // 2,
            n // 2 + 1,
            n - 3,
            n - 2,
            n - 1,
            rng.integers(n, size=count - 9),
        ]
    ).astype("i8")


def digest(*a):
    h = sha256()
    for x in a:
        h.update(np.asarray(x, dtype=x.dtype.newbyteorder("<")).tobytes())
    return h.hexdigest()


def direct(n, mode, ix):
    x = extension("stride").sample(n, mode, np.arange(n, dtype="i8"))
    m, c, u = x[None, :, :, None].transpose(2, 0, 1, 3)
    return solve(m, c, u[..., None]).ravel()[ix]


def compare(e, mode):
    check(mode in (0, 1) and 12 <= e <= 36)
    name = NAMES[mode]
    n = 2**e + 1
    s = 2 ** (e // 2)
    ix = probes(e)
    print("begin", e, name, n, s, flush=True)
    lib = extension("stride")
    row = lib.whole(n, mode, s, ix)
    sample = row.pop("sample")
    check(row["recovered"] == n and row["retained"] == (n + s - 2) // s + 1)
    check(row["maximum"] <= 1 and row["bound"] < 1e-8)
    certified = np.nextafter(row["bound"] + ALLOWANCE, np.inf)
    wall = sum(row[t] for t in ("block", "solve", "check"))
    print("all", e, name, "seconds", round(wall, 4), "max", row["bound"], flush=True)
    gap = ""
    if e <= 20:
        gap = float(abs(direct(n, mode, ix) - sample).max())
        check(gap < 1e-11)
    t = perf_counter()
    a = lib.generated(n, mode, ix, EPS, CAP, False)
    local = perf_counter() - t
    check((np.diff(a[:, :, 0], axis=1) >= 0).all() and (np.diff(a[:, :, 1], axis=1) <= 0).all())
    base = dict(exponent=e, path=name, n=n, s=s, requests=len(ix), positions=digest(ix))
    record = dict(
        **base,
        **row,
        seconds=wall,
        index_bytes=ix.nbytes,
        cross_bytes=a.nbytes,
        all_error=certified,
        direct_gap=gap,
        answer=digest(sample),
        local=local,
        proof=digest(a),
    )
    checks = []
    for j, tol in enumerate(EPS):
        lo, hi, mid, err, work, depth, status = a[:, j].T
        miss = np.maximum(lo - sample, sample - hi)
        check(miss.max() <= certified and (status == (err <= tol)).all())
        checks.append(
            dict(
                **base,
                tol=tol,
                sites=work.mean(),
                largest=int(work.max()),
                radius=int(depth.max()),
                failures=int((status == 0).sum()),
                outside=int((miss > 0).sum()),
                unexplained=int((miss > certified).sum()),
                gap=max(miss.max(), 0.0),
                error=abs(mid - sample).max(),
                width=err.max(),
            )
        )
    return record, checks


def main():
    directory = CACHE / "stride"
    directory.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True)
    records, checks = [], []
    for e in SIZES:
        for mode in [0, 1] if e <= 30 else [0]:
            record, pts = compare(e, mode)
            (directory / f"whole-{e}-{mode}.json").write_text(
                json.dumps([record, pts], allow_nan=False)
            )
            records.append(record)
            checks.extend(pts)
    write("stride_full", records)
    write("stride_checks", checks)


if __name__ == "__main__":
    main()
