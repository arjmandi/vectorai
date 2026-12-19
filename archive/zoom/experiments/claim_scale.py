"""Separate growth studies for hidden obligation coverage and numerical integration."""

import csv
import time

import numpy as np

from src.claim_field import certify, euler
from src.claim_mask import Requirements, gap_best
from src.clause_data import RESULTS


def make(n, style, seed):
    g = np.random.default_rng(seed)
    mean = (4.0 / max(n, 256)) if style == "rare" else 0.08
    p = np.minimum(0.95, g.exponential(mean, n))
    if style == "block":
        # Long nearly constant runs separated by largely independent boundary transitions.
        p[1:] = np.minimum(p[1:] * 0.03, 0.03)
        p[::41] = 0.15
        d = np.full(n, 0.998)
        d[::41] = 0.001
    elif style == "iid":
        d = 0.0
    else:
        d = g.uniform(0.0, 0.99, n)
    return Requirements(p, p + (1 - p) * d, np.ones(n, int))


def write(stream, row):
    writer = csv.DictWriter(stream, fieldnames=row)
    if stream.tell() == 0:
        writer.writeheader()
    writer.writerow(row)
    stream.flush()


def compare(n, style, cap, repeats):
    law = make(n, style, n * 517 + cap)
    caps = np.unique([1, cap // 4, cap // 2, cap])
    runs = []
    for rep in range(repeats):
        ref = {}
        order = ["branch", "gap", "prune"]
        for fast in order[rep % 3 :] + order[: rep % 3]:
            tick = time.perf_counter()
            a = (
                gap_best(law.p, law.q, law.cost, caps)
                if fast == "gap"
                else law.best(caps, prune=fast == "prune")
            )
            ref[fast] = (time.perf_counter() - tick, a)
        cold, x = ref["branch"]
        hot, y = ref["prune"]
        gap, z = ref["gap"]
        drift = float(np.max(np.abs(x.log_mass - y.log_mass)))
        other = float(np.max(np.abs(z.log_mass - y.log_mass)))
        disagree = int(np.any(x.shown != y.shown, axis=1).sum())
        change = int(np.any(z.shown != y.shown, axis=1).sum())
        assert drift < 1.0e-7 and other < 1.0e-7
        runs.append((hot, cold, gap))
    hot, cold, gap = np.median(runs, axis=0)
    return dict(
        n=n,
        kind=style,
        budget=cap,
        columns=cap + 1,
        repeat=repeats,
        retained=y.peak,
        all_peak=x.peak,
        visits=y.visits,
        all_visits=x.visits,
        created=y.pushed,
        drift=drift,
        changed=disagree,
        fast=hot,
        slow=cold,
        factor=cold / hot,
        gap=gap,
        direct=gap / hot,
        gap_drift=other,
        gap_changed=change,
        gap_cells=z.visits,
        gap_edges=z.pushed,
        log_mass=y.log_mass[-1],
    )


def scale():
    make(40, "rare", 7).best([8])
    gap_best([0.1], [0.5], [1], [1])
    with open(RESULTS / "claim_scale.csv", "w") as f:
        for style in ["iid", "block", "rare"]:
            for n, cap, r in (
                (64, 8, 7),
                (256, 32, 7),
                (1024, 64, 5),
                (1024, 128, 5),
                (1024, 256, 3),
                (1024, 512, 3),
                (2048, 512, 3),
                (16384, 16, 3),
            ):
                row = compare(n, style, cap, r)
                write(f, row)
                print("scale", style, n, cap, round(row["factor"], 2), row["changed"], flush=True)
        for n in (131072, 1048576):
            row = compare(n, "rare", 8, 3)
            write(f, row)
            print("scale", "rare", n, 8, round(row["factor"], 2), row["changed"], flush=True)


def stress():
    with open(RESULTS / "claim_steps.csv", "w") as f:
        for style in ("rare", "block"):
            for n in (32, 512, 4096):
                caps = [1, 4, 8, 16]
                draws = [make(n, style, 713 + 11 * i) for i in range(12)]
                ref = [law.best(caps) for law in draws]
                for steps in (1, 2, 4, 16, 64, 256, 1024, 4096, 65536, 1048576):
                    stats = []
                    tick = time.perf_counter()
                    for law, gold in zip(draws, ref, strict=True):
                        c = certify(law, steps, caps)
                        score = np.exp(law.evidence(c.decisions))
                        optimum = np.exp(gold.log_mass)
                        err = np.maximum(0.0, optimum - score)
                        assert np.all(err <= c.regret + 1e-10)
                        variation = np.abs(
                            score - np.exp(euler(law, steps)[0].evidence(c.decisions))
                        )
                        for i in range(len(caps)):
                            stats.append(
                                (
                                    c.resets,
                                    c.coupling,
                                    c.regret[i],
                                    err[i],
                                    variation[i],
                                    np.any(c.decisions[i] != gold.shown[i]),
                                    c.regret[i] < 0.001,
                                )
                            )
                    a = np.array(stats)
                    write(
                        f,
                        dict(
                            kind=style,
                            n=n,
                            substeps=steps,
                            cells=n * steps,
                            instances=len(stats),
                            stiff=a[:, 0].mean(),
                            coupling=a[:, 1].mean(),
                            bound=a[:, 2].mean(),
                            worst_bound=a[:, 2].max(),
                            max_loss=a[:, 3].max(),
                            mean_loss=a[:, 3].mean(),
                            max_drift=a[:, 4].max(),
                            changes=int(a[:, 5].sum()),
                            certified=int(a[:, 6].sum()),
                            seconds=time.perf_counter() - tick,
                        ),
                    )
                    print(
                        "steps", style, n, steps, int(a[:, 5].sum()), int(a[:, 6].sum()), flush=True
                    )


if __name__ == "__main__":
    scale()
    stress()
