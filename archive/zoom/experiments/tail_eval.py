"""Small two-title signatures vs sparse count recurrence, explicit marginals and full numerical decisions."""

import sys
import time

import numpy as np

from src.moments import decision
from src.support import contributions, distribution
from src.tails import ORDERS, Batch, choose, library

from .common import write
from .kernel_eval import panel

MERGE = "--merge" in sys.argv
FAST = "--fast" in sys.argv or MERGE
PREFIX = "merge_" if MERGE else ("compact_" if FAST else "tails_")
RNG = np.random.default_rng(2357)


def synthetic(d, n, kind):
    rng = np.random.default_rng(17402 + d)
    for _i in range(n):
        pos = rng.integers(d // 3, d * 2 // 3)
        p = rng.uniform(0.25, 1.75, d) / d
        chosen = rng.choice(d, 12, replace=False)
        p[chosen] = rng.uniform(0.09, 0.73, 12)
        if kind == "tie":
            p[0] = 0.975
            p[1] = 0.975 - 1.0e-13
        elif kind == "mixed":
            p[rng.choice(d, min(85, d // 3), replace=False)] = rng.uniform(
                0.001, 0.79, min(85, d // 3)
            )
        elif kind == "dense":
            p = rng.uniform(0.18, 0.88, d)
        elif kind == "close":
            p[0] = 0.975
            p[1] = 0.975 - 1.0e-5
        elif kind != "sparse":
            raise ValueError(kind)
        yield p[:pos], p[pos:]


def real(split, prior):
    for rec, *_ in panel(split, prior):
        unit = rec.components[np.argmax(rec.weights)]
        yield tuple(x[1] for x in unit)


def reference(laws):
    out = np.full((len(laws), 9), -1)
    for i, (a, b) in enumerate(laws):
        ids = np.arange(len(a) + len(b))
        d = distribution(len(ids), [1.0], [((ids[: len(a)], a), (ids[len(a) :], b))])
        path, stop = decision(contributions(d))
        out[i, : len(path)] = path
        out[i, 8] = stop
    return out


def evaluate(tag, d, cases, reps=7):
    n = len(cases)
    batch = Batch(cases)
    active = d <= 512
    ref = reference(cases) if active else np.full((n, 9), -1)
    metrics = []
    runners = []
    for mode, orders in ORDERS.items():
        if mode in ("two_terms", "control"):
            continue
        if not FAST and mode not in ("field", "counts", "marginal"):
            continue
        for k in orders:
            run, reader = batch.writer(mode, k, fast=FAST, merge=MERGE)
            run()
            results = reader.query().copy()
            runners.append((mode, k, run, reader, results))
    proof_count = np.zeros(n, int)
    independent = np.zeros((n, 2), bool)
    for mode, k, _, _, result in runners:
        if mode == "marginal":
            continue
        yes = result[:, -1] == 1
        check = yes & (ref[:, 8] >= 0)
        if not (ref[check] == result[check, :9]).all():
            raise AssertionError(
                (tag, d, mode, k, np.flatnonzero(check & (ref != result[:, :9]).any(axis=1))[:4])
            )
        ref[yes] = result[yes, :9]
        proof_count += yes
        if mode in ("field", "counts"):
            independent[yes, int(mode == "counts")] = True
    valid = ref[:, 8] >= 0
    elapsed = np.zeros((reps, len(runners), 2))
    loops = max(1, min(384, int(3600 / n)))
    for i in range(reps):
        for j in RNG.permutation(len(runners)):
            mode, k, run, reader, result = runners[j]
            repeat = loops if d * n < 64000 else 1
            start = time.perf_counter()
            for _ in range(repeat):
                run()
            elapsed[i, j, 0] = (time.perf_counter() - start) / repeat
            start = time.perf_counter()
            for _ in range(loops):
                reader.query()
            elapsed[i, j, 1] = (time.perf_counter() - start) / loops
            assert np.array_equal(result, reader.out)
    for j, (mode, k, _, reader, result) in enumerate(runners):
        times = elapsed[:, j] * 1.0e6 / n
        diff = (ref != result[:, :9]).any(1)
        done = result[:, 9] >= 1
        checked = valid & done
        metrics.append(
            dict(
                kind=tag,
                d=d,
                cases=n,
                reference=int(active),
                cert_by_both=independent.all(1).sum(),
                resolved_by_any=valid.sum(),
                method=mode,
                order=k,
                nodes=(choose(d) if d and mode in ("field", "cascade") else 0),
                code_bytes=reader.size,
                table_bytes=reader.table.nbytes if mode in ("field", "cascade") else 0,
                source_bytes=batch.prob.nbytes / n + batch.boundaries.nbytes / n,
                certified=(result[:, 9] == 1).sum(),
                crosschecked=checked.sum(),
                changed=(checked & diff).sum(),
                unresolved=(~done).sum(),
                write_us=np.median(times[:, 0]),
                read_us=np.median(times[:, 1]),
                combined_us=np.median(times.sum(1)),
                q1_us=np.quantile(times.sum(1), 0.25),
                q3_us=np.quantile(times.sum(1), 0.75),
                field_setup_s=batch.seconds if mode in ("field", "cascade") else 0,
                repeats=reps,
            )
        )
    print(
        tag,
        d,
        n,
        "checked",
        int(valid.sum()),
        "both",
        int(independent.all(1).sum()),
        "certs",
        [(r["certified"].item(), round(float(r["combined_us"]), 2)) for r in metrics],
        flush=True,
    )
    return metrics


def main():
    library()
    for arg in sys.argv[1:]:
        if arg in ("--fast", "--merge"):
            continue
        rows = []
        if arg == "real":
            for split, prior in [("test", "lexical"), ("hold", "lexical"), ("test", "fit")]:
                rows.extend(evaluate(split + "_" + prior, 0, list(real(split, prior))))
        elif arg == "scale":
            for d, n in [
                (128, 512),
                (512, 256),
                (2048, 128),
                (8192, 128),
                (32768, 64),
                (131072, 24),
                (1048576, 8),
            ]:
                for kind in (
                    ["sparse", "mixed", "dense", "tie", "close"]
                    if d in [512, 8192, 32768]
                    else ["sparse", "mixed", "dense"]
                ):
                    rows.extend(evaluate(kind, d, list(synthetic(d, n, kind)), 5))
                    write(PREFIX + arg, rows)
        else:
            raise ValueError(arg)
        write(PREFIX + arg, rows)


if __name__ == "__main__":
    main()
