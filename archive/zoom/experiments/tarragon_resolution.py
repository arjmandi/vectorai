"""Numerical resolution checks with no grading, article labels or source publication."""

import hashlib
import sys

import numpy as np

from src import borage, chervil_store
from src.chervil import stream
from src.cumin_read import adapted
from src.guten import check
from src.tarragon import Space
from src.velocity_store import check_seals

from .common import write
from .fennel_choose import public

LEVELS = {
    "first": 1.0e3,
    "loose": 1.0e-2,
    "middle": 1.0e-4,
    "principal": 1.0e-7,
    "reference": 1.0e-10,
}


def spaces(mode, part):
    old = mode == "original"
    reader = stream(part) if old else adapted(part)
    store = chervil_store.requests(part) if old else borage.requests(part)
    for e, p in zip(store, reader, strict=True):
        yield e, Space.make(e, p)


def survey(s):
    values = {}
    plans = {}
    for key, tol in LEVELS.items():
        law, ref, pi = s.fit(tolerance=tol, audit=True)
        nu = s.expand(law.mass, ref, pi)
        values[key] = nu
        plans[key] = law
    r = plans["principal"]
    check(plans["first"].sweeps == 1)
    check(np.allclose(plans["first"].mass, r.one, rtol=1.0e-12, atol=1.0e-18))
    p = values["principal"]
    v = values["reference"]
    h = s.where[:, 2]
    # Explicit summation over the expanded states in reverse source order.
    grouped = np.bincount(h[::-1], weights=p[::-1], minlength=len(r.mass))
    a = s.A @ r.mass
    b = s.A @ grouped
    group_error = float(np.max(np.abs(grouped - r.mass), initial=0))
    measure_error = float(np.max(np.abs(a - b), initial=0))
    check(max(group_error, measure_error) < 1.0e-9 * (1 + p.sum()))
    dimensions = dict(
        states=len(h),
        occurrences=int(s.where[:, 3].sum()),
        groups=len(r.mass),
        largest=int(np.bincount(h).max(initial=0)),
        rows=len(s.A),
        nonzero=int(s.A.sum()),
        unsupported=int((~s.A.any(1)).sum()),
        constant=r.constant,
        group_error=group_error,
        measure_error=measure_error,
    )
    tests = []
    for key, y in values.items():
        f = plans[key]
        delta = y - v
        L1 = float(np.abs(delta).sum())
        radius = max(np.maximum(delta, 0).sum(), np.maximum(-delta, 0).sum())
        bound = -np.expm1(-radius)
        tests.append(
            dict(
                sweeps=f.sweeps,
                gap=f.gap,
                residual=f.residual,
                drift=f.drift,
                maximum=float(np.abs(delta).max(initial=0)),
                absolute=L1,
                normalized=L1 / v.sum() if len(v) else 0.0,
                bound=bound,
                changed=int(bool(len(v)) and y.argmax() != v.argmax()),
            )
        )
    return dimensions, tests


def report(mode, part, reader):
    stats = []
    points = []
    signature = hashlib.sha256()
    for i, (_, s) in enumerate(reader):
        dimensions, tests = survey(s)
        signature.update(np.asarray(list(dimensions.values()), "<f8").tobytes())
        signature.update(np.asarray([list(t.values()) for t in tests], "<f8").tobytes())
        stats.append(dimensions)
        points.append(tests)
        if (i + 1) % 500 == 0:
            print(mode, part, i + 1, flush=True)
    n = len(stats)
    meta = dict(mode=mode, part=part, n=n)
    rows = []
    for level, items in [("space", stats)] + [
        (k, [t[j] for t in points]) for j, k in enumerate(LEVELS)
    ]:
        keys = list(items[0])
        arr = np.array([list(r.values()) for r in items], "d")
        check(np.isfinite(arr).all() and (arr >= 0).all())
        for key, x in zip(keys, arr.T, strict=True):
            rows.append(
                dict(
                    **meta,
                    level=level,
                    metric=key,
                    total=float(x.sum()),
                    mean=float(x.mean()),
                    median=float(np.median(x)),
                    p95=float(np.quantile(x, 0.95)),
                    maximum=float(x.max()),
                )
            )
    return [{**meta, "sha": signature.hexdigest()}], rows


def run(mode, part, action):
    check(
        mode in ("original", "trained")
        and part in ("val", "eval")
        and action in ("export", "verify")
    )
    base = "tarragon_" + mode + "_" + part
    check_seals(
        "TARRAGON-PLAN",
        "TARRAGON-SPACE-PLAN",
        "TARRAGON-RESOLUTION-PLAN",
        "TARRAGON-CORE",
        "TARRAGON-RESOLUTION-CODE",
        "SORREL-ORDER-CODE",
        "CHERVIL-CORE",
        "CHERVIL-STORE-CODE",
        ("CHERVIL" if mode == "original" else "BORAGE") + "-" + part.upper() + "-SCORES",
    )
    if mode == "trained":
        check_seals(
            "BORAGE-SCORE-CODE",
            "CUMIN-READ-CODE",
            "CUMIN-READ-" + ("TRAIN" if part == "val" else "VALIDATION"),
        )
    if action == "verify":
        check_seals(base.replace("_", "-").upper() + "-RESOLUTION")
    h, v = report(mode, part, spaces(mode, part))
    check(h[0]["n"] == (887 if part == "val" else 7830))
    for key, rows in (("hash", h), ("resolution", v)):
        name = base + "_" + key
        if action == "export":
            write(name, rows)
        check(public(name) == [{k: str(x) for k, x in row.items()} for row in rows])
    print("verified", mode, part, action, h[0]["sha"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
