"""Choose numerical precision on three development communities. No graded data."""

import json
import os
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.access_rank import invoice
from src.data import OUT
from src.harmonic_check import Adaptive

from .common import write
from .conserve_data import load
from .forum_index import DEV
from .rank_select import record

CARD = OUT / "brush/harmonic.json"


def single():
    for k in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        if os.getenv(k) != "1":
            raise ValueError(f"Run with {k}=1")


def variants():
    for mode, cuts, mids in [
        ("rank", range(2, 9), (0, 5, 6, 8, 10)),
        ("count", range(4, 8), (0, 6)),
        ("basis", (8, 10, 11, 12, 13, 14), (0,)),
    ]:
        for i in cuts:
            for j in mids:
                if not j or j > i:
                    yield f"{mode}_{i}_{j}", dict(start=i, middle=j, mode=mode)


def run():
    single()
    a, b = load()
    plans = dict(variants())
    tests = {k: Adaptive(32, a, b, **v) for k, v in plans.items()}
    rng = np.random.default_rng(53523)
    rows = []
    for task in DEV:
        x, p, _, target = record(task)
        fee = x.bcost
        budget = invoice(fee, 0.5)
        for obj in tests.values():
            obj.buy(p[:50], fee[:50], budget[:1])
        for r in range(3):
            for j, name in enumerate(rng.permutation(list(plans))):
                obj = tests[name]
                start = clock()
                result = obj.buy(p, fee, budget)
                dt = clock() - start
                rows.append(
                    dict(
                        task=task,
                        n=len(p),
                        rep=r,
                        place=j,
                        key=name,
                        seconds=dt,
                        changes=(result.paid != target).any(1).sum(),
                        initial=(result.first != target).any(1).sum(),
                        nodes=result.examined.sum(),
                        exact=result.exact.sum(),
                        refined=(result.level > 0).sum(),
                        **plans[name],
                    )
                )
            print(task, r, flush=True)
    write("harmonic_dev", rows)
    df = pd.DataFrame(rows)
    means = (
        df.groupby(["key", "task"])
        .median(numeric_only=True)
        .reset_index()
        .groupby("key")
        .sum(numeric_only=True)
    )
    choices = []
    for k, v in plans.items():
        z = means.loc[k]
        choices.append(
            dict(
                key=k,
                valid=bool((df.loc[df.key == k, "changes"] == 0).all()),
                **v,
                seconds=z.seconds,
                n=z.n,
                nodes=z.nodes,
                exact=z.exact,
                refined=z.refined,
                initial=z.initial,
                changes=z.changes,
            )
        )
    write("harmonic_choices", choices)
    valid = [c for c in choices if c["valid"]]
    result = {}
    for mode in ("all", "rank", "count", "basis"):
        winner = min(
            (c for c in valid if c["mode"] == mode or mode == "all"), key=lambda x: x["seconds"]
        )
        result[mode] = plans[winner["key"]]
        print(mode, winner)
    CARD.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
