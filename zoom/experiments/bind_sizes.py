"""Scale up exact phrase prices on controlled instances. Solve and verify separately."""

import csv
import hashlib
import io
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np

from src.bind import Line, build, check
from src.level_batch import compile_field
from src.native import extension

SIZES = (384, 1536, 6144, 24576, 98304, 393216, 1000000)
PATTERNS = ("short", "cross")
SEED = 48121
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/bind_sizes.csv"


def source(n, mode, scale):
    rng = np.random.default_rng(SEED + n)
    w = rng.integers(1, 10001, size=n, dtype=np.int64)
    x = np.arange(n, dtype=np.int64)
    check(mode in PATTERNS)
    if mode == "short":
        stop = np.minimum(2 * n, x + rng.integers(1, 17, size=n, dtype=np.int64))
    else:
        stop = n + 1 + rng.permutation(x)
    return Line.make([2 * n * scale], 7 * scale), np.column_stack([x, stop]) * scale, w


def previous(extended, w):
    # The floats see the same unordered endpoints, including every tied start.
    u, inv = np.unique(extended.ravel(), return_inverse=True)
    a = inv.reshape(-1, 2)
    a0 = a[:, 0]
    a1 = a[:, 1]
    starts = np.bincount(a0, minlength=len(u))
    ends = np.bincount(a1, minlength=len(u))
    mask = np.cumsum(starts - ends)[:-1] > 0
    ix = np.r_[0, np.cumsum(mask)]
    g = np.diff(u)[mask]
    z, d = compile_field(g.astype(float), [0, len(g)], ix[a0], ix[a1], w / w.sum(), [0, len(w)])
    return u[:-1][mask], z * float(w.sum()), d


def priorcheck(prices, result):
    x, y, d = result
    check((prices[np.argsort(prices[:, 0]), 0] == x).all())
    v = y[x.searchsorted(prices[:, 0])]
    u = prices[:, 2] / prices[:, 3]
    tie = (prices[:-1, 2:] == prices[1:, 2:]).all(1)
    # Differences for adjacent entries in exact rank order.
    return dict(
        other_steps=int(d[0, 0]),
        error=float(np.max(abs(v - u))),
        relative=float(np.max(abs(v - u) / u)),
        inversions=int((~tie & (v[:-1] <= v[1:])).sum()),
        ties=int(tie.sum()),
        separated=int((tie & (v[1:] != v[:-1])).sum()),
    )


def digest(x):
    return hashlib.sha256(memoryview(x).cast("B")).hexdigest()


def methods(n, kind, scale):
    out = ["record"]
    if scale == 1:
        if n <= 6144:
            out.append("direct")
        if n <= (98304 if kind == "short" else 6144):
            out.append("window")
    return out


def measure(n, kind, scale=1, reference=None):
    line, s, w = source(n, kind, scale)
    a = line.lift(s)
    menu = methods(n, kind, scale)
    reps = 1 if scale > 1 or n > 98304 else (3 if n > 6144 else 5)
    times = {k: [] for k in (*menu, "audit")}
    details = {
        k: -1 for k in ["other_steps", "error", "relative", "inversions", "ties", "separated"]
    }
    visited = -1
    for i in range(reps):
        raw = None
        other = None
        records = None
        r = i % len(menu)
        for k in menu[r:] + menu[:r]:
            start = time.perf_counter()
            if k == "record":
                records = extension("bind").build(a, w, False)
            elif k == "direct":
                raw = extension("bind").build(a, w, True)
            else:
                other = previous(a, w)
            times[k].append(time.perf_counter() - start)
        x, *_ = records
        if n <= 98304:
            agree = build(line, s, w)
            check(np.array_equal(agree.prices, x))
        if raw is not None:
            check(np.array_equal(raw[0], x))
            visited = raw[7]
        if other is not None:
            details = priorcheck(x, other)
        start = time.perf_counter()
        groups, pieces, peak = extension("bind_audit").verify(x, a, w)
        times["audit"].append(time.perf_counter() - start)
        if i == 0:
            target = digest(x)
        else:
            check(target == digest(x))
    # Verify equivariance of every switch with respect to the unit of length.
    from src.bind import Statistics

    homogeneous = -1
    if scale > 1:
        check(x.shape == reference.shape and (x[:, :2] == reference[:, :2] * scale).all())
        # w <= 10000*m. Use cancellation rather than crossing large products.
        g = np.gcd(reference[:, 2], scale)
        check((reference[:, 2] // g == x[:, 2]).all())
        check((reference[:, 3] * (scale // g) == x[:, 3]).all())
        homogeneous = 1
    t = {k: median(times[k]) if k in times else -1 for k in ("record", "direct", "window", "audit")}
    row = dict(
        mode=kind,
        n=n,
        unit=scale,
        end=2 * n * scale,
        charge=line.fee,
        mass=int(w.sum()),
        ranges=len(x),
        groups=groups,
        assignments=pieces,
        heap=peak,
        **asdict(Statistics(*records[1:])),
        direct_steps=visited,
        homogeneous=homogeneous,
        **details,
        repeats=reps,
        **t,
        ratio_direct=t["direct"] / t["record"] if t["direct"] > 0 else -1,
        ratio_window=t["window"] / t["record"] if t["window"] > 0 else -1,
        smallest=min(times["record"]),
        largest=max(times["record"]),
        sha256=target,
    )
    return row, x


def recipe():
    for n in SIZES:
        for kind in PATTERNS:
            yield n, kind, 1
            if n in (1536, 1000000):
                yield n, kind, 10**6


def output(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    with OUT.open("xb") as f:
        f.write(buf.getvalue().encode())


def main(verify_only):
    if verify_only:
        with OUT.open() as f:
            old = list(csv.DictReader(f))
        check(len(old) == len(list(recipe())))
    else:
        check(not OUT.exists())
    measure(64, "short")
    measure(64, "cross")
    ref = None
    rows = []
    for n, kind, scale in recipe():
        row, block = measure(n, kind, scale, ref)
        if verify_only:
            expected = old[len(rows)]
            for k, v in row.items():
                if k not in (
                    "audit",
                    "record",
                    "window",
                    "direct",
                    "ratio_window",
                    "ratio_direct",
                    "smallest",
                    "largest",
                    "error",
                    "relative",
                    "inversions",
                    "separated",
                    "other_steps",
                ):
                    check(str(v) == expected[k])
        rows.append(row)
        print(
            n,
            kind,
            scale,
            len(block),
            row["depth"],
            row["limit"],
            round(row["record"], 5),
            row["sha256"][:9],
            flush=True,
        )
        ref = block if scale == 1 and n in (1536, 1000000) else None
        del block
    if not verify_only:
        output(rows)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
