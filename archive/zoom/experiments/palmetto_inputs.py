"""Reopen all columns without a target and test future- and order-invariance."""

import sys

import numpy as np

from src.data import CACHE
from src.guten import check
from src.lavender import compress
from src.lobelia import panel
from src.palmetto import (
    BLENDS,
    FORMS,
    TRI,
    WHOLE,
    direct,
    factor,
    memories,
    observe,
    quadratic_area,
    sequence,
    verify,
)
from src.palmetto_options import ENGLISH
from src.sumac_data import table
from src.tamarind import fingerprint
from src.velocity_store import check_seals

from .common import write
from .hibiscus_fit import data
from .lobelia_read import ARMS, read

HOME = CACHE / "palmetto"


def fixed():
    check_seals(
        "PALMETTO-PLAN",
        "PALMETTO-FIT-PLAN",
        "PALMETTO-GRADE-PLAN",
        "PALMETTO-CORE",
        "PALMETTO-INPUT-CODE",
        "LOBELIA-INPUTS",
        "HIBISCUS-FIT-CODE",
        "LAVENDER-FIT-CORE",
        "LAVENDER-CORE",
    )
    check(ARMS == ENGLISH)


def stream(part):
    fixed()
    p = panel(part)
    z = data("canonical", part)
    w = z["words"].astype(int)
    early = compress(z)
    later = np.stack([read(m, part) for m in ENGLISH], axis=2)
    y = np.concatenate((early, later), axis=2)
    check(np.array_equal(w, z["words"]))
    check(np.array_equal(np.diff(w, axis=1) == 0, np.diff(p.lookup, axis=1) == 0))
    verify(y, w)
    return y, w


def commit(name, rows, act):
    check(act in ("export", "verify"))
    if act == "export":
        write(name, rows)
    old = table(name)
    for x, y in zip(old, rows, strict=True):
        check(set(x) == set(y))
        for k, b in y.items():
            if k.endswith("seconds"):
                check(float(x[k]) >= 0 and b >= 0)
            else:
                check(x[k] == str(b), f"Changed {name} field {k} {x[k]} {b}")
    print(name, act, len(rows), flush=True)


def inspect_block(z, w):
    area = sequence(z, w, "area")[:, :, WHOLE:]
    d = float(np.max(np.abs(area - direct(z))))
    q = float(np.max(np.abs(area - quadratic_area(memories(z, w)))))
    check(max(d, q) < 1.0e-10)
    same = np.diff(w, axis=1) == 0
    check(not np.diff(area, axis=1)[same].any())
    for form in FORMS:
        a = sequence(z, w, form)
        check(np.array_equal(a[::-1], sequence(z[::-1], w[::-1], form)))
        check(not np.diff(a, axis=1)[same].any())
        for j in (1, 2, 3):
            past = z.copy()
            first = w.copy()
            past[:, j:] = past[:, j - 1 : j]
            first[:, j:] = first[:, j - 1 : j]
            b = sequence(past, first, form)
            check(np.array_equal(a[:, :j], b[:, :j]))
            check((b[:, j:] == a[:, j - 1 : j]).all())
    return d, q, (np.abs(area) > 1.0e-10).any(2).sum(0)


def examine(part, values, scale, blend):
    scores, w = values
    x = observe(scores, w, scale, blend)
    rows = [inspect_block(x[i : i + 100], w[i : i + 100]) for i in range(0, len(x), 100)]
    n = sum(v[2] for v in rows)
    check(n[0] == 0)
    active = len(w) + int((np.diff(w, axis=1) > 0).sum())
    return dict(
        part=part,
        blend=blend,
        n=len(w),
        observations=active,
        unchanged=w.size - active,
        streams=scores.shape[2],
        features=x.shape[2],
        areas=len(TRI[0]),
        nonzero48=n[1],
        nonzero112=n[2],
        nonzero224=n[3],
        direct_error=max(v[0] for v in rows),
        history_error=max(v[1] for v in rows),
        source=fingerprint(scores, w),
        scale=fingerprint(scale),
        observed=fingerprint(x),
    )


def run(act):
    dev = stream("dev")
    scale = factor(dev[0])
    rows = []
    for part in ("dev", "test"):
        source = dev if part == "dev" else stream(part)
        for blend in BLENDS:
            row = examine(part, source, scale, blend)
            rows.append(row)
            print(part, blend, row["observations"], row["history_error"], flush=True)
    commit("palmetto_inputs", rows, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
