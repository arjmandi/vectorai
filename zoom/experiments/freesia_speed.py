"""Test the compact greedy calculation against the library without evaluating meanings."""

from time import perf_counter as clock

import numpy as np

from src.freesia import batches
from src.freesia_device import generate
from src.guten import check
from src.velocity_store import check_seals

from .common import write
from .freesia_probe import example, load, native
from .rooted_data import tab


def run(net, rows, k):
    out = {}
    meta = []
    for ix in batches(rows, k, 13000):
        a, b = generate(net, [rows[j] for j in ix])
        meta.append(b)
        for j, v in zip(ix, a, strict=True):
            out[j] = v
    return [out[i] for i in range(len(rows))], meta


def main():
    check_seals("FREESIA-DEVICE", "FREESIA-PROBE", "MAGNOLIA-DEVICE")
    m, p = example()
    net = load()
    check(p.key() == tab("freesia_probe")[0]["sha"])
    ranking = np.argsort(list(map(len, p.ids)), kind="stable")
    selected = ranking[np.linspace(0, len(ranking) - 1, 48).astype(int)]
    rows = [p.ids[i] for i in selected]
    generate(net, rows[:2])
    ref = [native(net, [q])[0] for q in rows]
    checks = []
    for k in (16, 48, 96):
        start = clock()
        v, bills = run(net, rows, k)
        elapsed = clock() - start
        changed = sum(a != b for a, b in zip(ref, v, strict=True))
        info = dict(
            book=m["book"],
            n=len(v),
            limit=k,
            calls=len(bills),
            changed=changed,
            seconds=elapsed,
            margin=min(r["min_gap"] for r in bills),
            sha=p.key(),
            **{tag: sum(b[tag] for b in bills) for tag in ("padded", "scheduled", "used")},
        )
        print(k, changed, elapsed, info["margin"], flush=True)
        checks.append(info)
    write("freesia_schedule", checks)


if __name__ == "__main__":
    main()
