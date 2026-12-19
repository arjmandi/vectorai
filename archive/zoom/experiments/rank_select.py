"""Choose resolution on three timing-only development groups. No test labels."""

import json
from time import perf_counter as clock

import numpy as np

from src.access_rank import choose, invoice
from src.native import extension
from src.rank_receipt import allocate

from .access_eval import load
from .brush_labels import CACHE, DEST
from .common import write
from .forum_cases import Input
from .forum_index import DEV

CARD = DEST / "rank.json"


def masks(value, fee):
    return choose(np.maximum(value, 0.0), fee, np.zeros_like(fee, bool), 0.5, 0.5)


def record(name):
    x = Input.read(name)
    with np.load(CACHE / f"{name}.npz") as f:
        p, y = f["p"], f["y"]
    return x, p, y, masks(y, x.bcost)


def choices():
    for method, sizes, factors in [
        ("impact", (32, 64, 96, 128, 160, 192, 256, 384, 512), (1, 2, 4, 8)),
        *((m, (64, 128, 256), (2,)) for m in ("count", "mass", "spread")),
    ]:
        for i in sizes:
            for j in factors:
                yield f"{method}_{i}_{j}", dict(start=i, factor=j, scheme=method)


def run():
    t = clock()
    extension("rank_receipt")
    built = clock() - t
    net, _ = load()
    a, b = net.off[0], net.on[0]
    cases = {name: record(name) for name in DEV}
    options = dict(choices())
    scores = {k: [] for k in options}
    rows = []
    rng = np.random.default_rng(4137)
    for rep in range(3):
        for h, k in enumerate(rng.permutation(list(options))):
            total = 0.0
            for name, (x, p, _, ref) in cases.items():
                t = clock()
                w = allocate(p, a, b, x.bcost, invoice(x.bcost, 0.5), **options[k])
                duration = clock() - t
                total += duration
                rows.append(
                    dict(
                        name=name,
                        method=k,
                        repetition=rep,
                        place=h,
                        n=len(p),
                        seconds=duration,
                        errors=np.sum(w.paid != ref),
                        events=w.events.sum(),
                        first_changes=np.sum(w.first != ref),
                        exact=w.exact.sum(),
                        visits=w.visits.sum(),
                        cells=w.cells.sum(),
                        initial=w.initial.sum(),
                        refined=(w.passes > 1).sum(),
                        max_rounds=w.rounds.max(),
                    )
                )
            scores[k].append(total)
            print(rep, k, round(total, 4), flush=True)
    write("rank_dev", rows)
    if any(v["errors"] for v in rows):
        raise ArithmeticError("Development discrepancy")
    board = sorted([(float(np.median(v)), k) for k, v in scores.items()])
    write("rank_select", [dict(method=k, seconds=v, **options[k]) for v, k in board])
    winner = board[0][1]
    result = dict(winner=winner, options=options[winner], built=built, communities=DEV)
    CARD.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    run()
