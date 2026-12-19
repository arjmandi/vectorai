"""Fresh priors and compiled interpolation tables. No retrieval judgments."""

import sys
import time

import numpy as np

from src.brush import PROBE, WIDTH
from src.flip_price import crossing
from src.review_gradient import evaluate
from src.tier_field import TierField

from .access_eval import load
from .brush_labels import CACHE, DEST
from .common import write

PROBES = {"two": 1491, "perturb": 1501, "several": 1511, "sparse": 1521}
OUT = DEST.parent / "tiers"


def generate(name, n):
    g = np.random.default_rng(PROBES[name])
    rows = []
    for i in range(n):
        if name == "sparse":
            stops = g.integers(1, WIDTH + 1)
            w = np.zeros(WIDTH)
            w[:stops] = np.exp(g.normal(0, g.uniform(0.1, 10.0), size=stops))
        else:
            count = g.integers(3, 11) if name == "several" else 2
            # A uniformly random composition, with every level represented.
            cuts = np.sort(g.choice(np.arange(1, WIDTH), count - 1, replace=False))
            sizes = np.diff(np.r_[0, cuts, WIDTH])
            gap = g.uniform(0.0, 40.0)
            scale = np.r_[0.0, np.sort(g.uniform(0.0, gap, size=count - 2)), gap]
            w = np.repeat(np.exp(-scale), sizes)
            if name == "perturb" or (name == "several" and i % 2):
                w *= np.exp(g.normal(0.0, 10 ** g.uniform(-9.0, -1.0), size=WIDTH))
        g.shuffle(w)
        other = g.uniform(0.001, 0.7)
        rows.append(np.r_[w / w.sum() * (1 - other), other])
    return np.asarray(rows)


def run(phase):
    net, _ = load()
    a, b = net.off[0], net.on[0]
    records = []
    OUT.mkdir(exist_ok=True, parents=True)
    if phase == "compile":
        for tag, ts in [("integral", ()), ("curve", PROBE)]:
            now = time.perf_counter()
            obj = TierField.construct(WIDTH, a, b, ts)
            t1 = time.perf_counter()
            path = OUT / (tag + ".npz")
            obj.save(path)
            t2 = time.perf_counter()
            back = TierField.load(path)
            t3 = time.perf_counter()
            assert np.array_equal(back.table, obj.table)
            records.append(
                dict(
                    name=tag,
                    breaks=len(obj.grid),
                    splits=WIDTH - 1,
                    n=(WIDTH - 1) * len(obj.grid),
                    times=len(ts),
                    compile_s=t1 - now,
                    write_s=t2 - t1,
                    open_s=t3 - t2,
                    bytes=path.stat().st_size,
                )
            )
            print(records[-1], flush=True)
        write("tier_compile", records)
        return
    if phase != "test":
        raise ValueError(phase)
    CACHE.mkdir(exist_ok=True, parents=True)
    for name in PROBES:
        p = generate(name, 1024)
        start = time.perf_counter()
        y = crossing(p, a, b)
        mid = time.perf_counter()
        x = np.r_[0.0, PROBE, 1.0]
        u, g = evaluate(p, a, b, np.broadcast_to(x[:, None], (len(x), WIDTH)))
        end = time.perf_counter()
        gap = abs(y.sum(1) - (u[:, -1] - u[:, 0])).max()
        if gap > 1.0e-10:
            raise ArithmeticError(gap)
        np.savez(CACHE / f"tier-{name}.npz", p=p, y=y, probe=g[:, 1:-1])
        records.append(
            dict(
                name=name,
                n=len(p),
                seconds=mid - start,
                probe_s=end - mid,
                seed=PROBES[name],
                gap=gap,
            )
        )
        print(records[-1], flush=True)
    write("tier_labels", records)


if __name__ == "__main__":
    run(sys.argv[1])
