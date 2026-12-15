"""Price the answer lists using the training reserve. No validation answers or requests."""

import csv
import json
import sys
from dataclasses import replace
from time import perf_counter

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.enumeration import canonical, intervals, records
from src.enumeration_model import MODELS
from src.enumeration_price import (
    METHOD_LIST,
    METHODS,
    Option,
    Parameters,
    Sweep,
    choose,
    counts,
    options,
)

from .common import write
from .enumeration_fetch import verify
from .enumeration_fit import EPOCHS, hash_order, predictions, weights

CHOICES = RESULTS / "enumeration_settings.json"


def read_scores(split, arm, epoch, data):
    source = digest(weights(arm, epoch))
    path = predictions(split, arm, epoch)
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["inventory"]) != hash_order(data) or str(archive["source"]) != source:
            raise ValueError("Wrong scores or input order")
        ptr, scores = archive["ptr"], archive["scores"]
    want = [len(item.x.words) for item in data]
    if (
        ptr.ndim != 1
        or ptr.dtype.kind not in "iu"
        or ptr[0] != 0
        or not np.array_equal(np.diff(ptr), want)
        or scores.shape != (sum(want), 2 if arm == "ends" else 3)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Corrupt or incomplete table")
    return [scores[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True)]


def replay(chosen, data):
    answers = np.zeros(3, np.int64)
    for x, raw, g in data:
        spans = chosen.param.decide(x, raw)["center"]
        answers += counts(g, canonical(x, spans))
    if tuple(answers) != (chosen.hits, chosen.returned, chosen.whole):
        raise ArithmeticError(f"Different decision in direct replay {chosen} {answers}")


def gridname(arm, epoch):
    return f"enumeration_{arm}_{epoch}_choices"


def toolbox(arm):
    return METHOD_LIST[:-1] if arm == "ends" else METHOD_LIST


def measure(arm, epoch):
    verify("MultiSpanQA_expand_data.zip")
    data = [item for item in records("train") if item.x.held]
    if len(data) != 1574:
        raise ArithmeticError("Unexpected reserve size")
    scores = read_scores("reserve", arm, epoch, data)
    source = [
        (r.x, raw, canonical(r.x, intervals(r.tags))) for r, raw in zip(data, scores, strict=True)
    ]
    state = Sweep()
    start = perf_counter()
    for i, args in enumerate(source, 1):
        state.add(*args)
        if i % 200 == 0:
            print(arm, epoch, i, round(perf_counter() - start, 3), flush=True)
    rows = list(options(arm, epoch, state))
    if len(rows) != 3550 + (arm != "ends"):
        raise ArithmeticError("Missing alternatives")
    print("grid", arm, epoch, len(rows), perf_counter() - start, flush=True)
    for method in toolbox(arm):
        winner = choose(z for z in rows if z.param.method == method)
        replay(winner, source)
        print(winner.row(), flush=True)
    write(gridname(arm, epoch), [z.row() for z in rows])


def finalize():
    winners = {}
    report = []
    hashes = {}
    for arm in MODELS:
        all_rows = []
        for epoch in range(1, EPOCHS + 1):
            path = RESULTS / (gridname(arm, epoch) + ".csv")
            hashes[path.name] = digest(path)
            hashes[f"{arm}-{epoch}"] = digest(weights(arm, epoch))
            scores = predictions("reserve", arm, epoch)
            hashes[scores.name] = digest(scores)
            with path.open(newline="") as stream:
                rows = [Option.parse(row) for row in csv.DictReader(stream)]
            expect = Sweep()
            expect.use_tags = arm != "ends"
            for j, (row, (p, _)) in enumerate(zip(rows, expect.options(), strict=True)):
                if (row.arm, row.epoch, row.index, row.n, row.param) != (arm, epoch, j, 1574, p):
                    raise ValueError("Grid out of order or incomplete")
            all_rows.extend(rows)
            for method in toolbox(arm):
                report.append(choose(z for z in rows if z.param.method == method).row())
        for method in toolbox(arm):
            group = [z for z in all_rows if z.param.method == method]
            best = choose(group)
            winners[f"{arm}_{method}"] = best
            if method == "argmax":
                continue
            original = [z for z in group if z.param == Parameters(method)]
            if len(original) != EPOCHS:
                raise ArithmeticError("Missing fixed decisions")
            winners[f"{arm}_{method}_original"] = next(z for z in original if z.epoch == best.epoch)
            winners[f"{arm}_{method}_fixed"] = choose(original)
        if arm == "ends":
            first = winners["ends_any"]
            fixed = [z for z in all_rows if z.epoch == first.epoch]
            for method in METHODS[1:]:
                # Isolate the formula. Neither weights nor calibration change here.
                param = replace(first.param, method=method)
                winners[f"same_{method}"] = next(z for z in fixed if z.param == param)
            for method in toolbox(arm)[1:]:
                winners[f"reprice_{method}"] = choose(z for z in fixed if z.param.method == method)
    if len({(z.target, z.n) for z in winners.values()}) != 1:
        raise ArithmeticError("Reference counts changed")
    by_arm = {}
    for arm in MODELS:
        available = {f"{arm}_{m}": winners[f"{arm}_{m}"] for m in toolbox(arm)}
        if arm == "ends":
            del available["ends_any"]
        by_arm[arm] = max(available, key=lambda k: available[k].merit)
    alternative = max(by_arm.values(), key=lambda k: winners[k].merit)
    print("best competitors", by_arm, alternative)
    manifest = dict(
        policies={k: z.row() for k, z in winners.items()},
        main="ends_any",
        direct=by_arm,
        best=alternative,
        hashes=hashes,
    )
    write("enumeration_epochs", report)
    write("enumeration_operating", [dict(key=k, **z.row()) for k, z in winners.items()])
    CHOICES.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    for k in ("ends_any", *by_arm.values()):
        print(k, winners[k].row(), flush=True)


def frozen():
    obj = json.loads(CHOICES.read_text())
    for name, value in obj["hashes"].items():
        if name.endswith(".csv"):
            path = RESULTS / name
        elif name.endswith(".npz"):
            path = predictions("reserve", name.split("-")[1], int(name[-5]))
        else:
            arm, epoch = name.split("-")
            path = weights(arm, int(epoch))
        if digest(path) != value:
            raise ArithmeticError(f"Changed artifact {name}")
    policies = {k: Option.parse(row) for k, row in obj["policies"].items()}
    return policies, obj["direct"], obj["best"]


if __name__ == "__main__":
    if sys.argv[1:] == ["final"]:
        finalize()
        frozen()
    else:
        measure(sys.argv[1], int(sys.argv[2]))
