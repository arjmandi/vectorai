"""Independent, restartable fitting of response and derivative readers on four books."""

import json
import sys
import time

import numpy as np
import torch

from src.data import ROOT
from src.edge_data import digest
from src.rays import ARMS, FORMATS, VALID, OutputFit, inputs, losses, schedule, select, teacher
from src.rays_data import FOLDER, HEADS, VOLUMES, archive, calibrate, original
from src.tangent import average, match
from src.tangent_data import load
from src.tangent_learn import encode

from .common import write
from .tangent_fit import Watch


def identity():
    return [
        digest(ROOT / f"{name}.sha256")
        for name in ("RAYS", "RAYS-FIT", "RAYS-ENCODE", "RAYS-INPUTS", "RAYS-CODE", "TANGENTS-CODE")
    ]


def paths(book, h):
    base = FOLDER / f"fit-{book}-{h:02}"
    return base.with_suffix(".npz"), base.with_suffix(".json")


def restore(book, h):
    path, stat = paths(book, h)
    record = json.loads(stat.read_text())
    if (
        record["code"] != identity()
        or record["sha256"] != digest(path)
        or record["book"] != book
        or record["head"] != h
        or len(record["grid"]) != 220
        or len(record["winners"]) != 41
    ):
        raise ValueError(f"Unbound head or incomplete choice {book} {h}")
    models = load(path)
    for r in record["winners"]:
        m = models[r["rule"]]
        if (
            len(m.k) != r["width"]
            or m.size != 33280
            or m.k.dtype != np.dtype(FORMATS[len(m.k)])
            or m.k.dtype != m.b.dtype
            or m.b.dtype != m.v.dtype
        ):
            raise ValueError("Coefficient precision or size error")
    return record


def keep(path, winners):
    # The single-reader files keep the precision paid for at selection time.
    data = {}
    for name, row in winners.items():
        m = row.mem
        data[name + "_k"], data[name + "_v"], data[name + "_b"] = m.k, m.v, m.b
    temp = path.with_suffix(".stage.npz")
    np.savez(temp, **data)
    temp.replace(path)


def fit(book, h):
    path, stat = paths(book, h)
    if path.exists() and stat.exists():
        return restore(book, h)
    timer = Watch()
    info = dict(book=book, head=h, code=identity())
    with timer.step("source"):
        source = original(book, h)
        q = calibrate(h, True, 4096)
        dev = calibrate(h, False, 512)
    with timer.step("teacher_fit"):
        use = schedule(ARMS)
        output = teacher(q, source, use)
    with timer.step("teacher_val"):
        valid, truth = inputs(dev, teacher(dev, source, schedule((VALID,))), VALID)
    info.update(
        positions=len(source.k),
        unique_train=sum(n for n, _ in use.values()),
        derivatives=sum(d for _, d in use.values()),
        directions=len(q),
        validation=len(valid),
    )
    print(
        "teacher", book, h, len(source.k), round(time.perf_counter() - timer.base[0], 3), flush=True
    )
    rows = []
    for t in FORMATS:
        with timer.step(f"partition_{t}"):
            compact = average(source, t)
            projected = match(source, compact)
        for arm in ARMS:
            prefix = f"{arm.name}_{t}"
            with timer.step("prepare_" + prefix):
                x, labels = inputs(q, output, arm)
                initial = OutputFit(x, projected, labels).fit(0.001)
                if not arm.field:
                    rows.extend(losses(arm, compact, 0, x, labels, valid, truth))
            with timer.step("train_" + prefix):
                trained = encode(
                    x, labels, initial, h, arm.field, checkpoints=(128, 512), batch=128
                )
            with timer.step("validate_" + prefix):
                for step, m in trained.items():
                    rows.extend(losses(arm, m, step, x, labels, valid, truth))
    with timer.step("save"):
        winners = select(rows)
        keep(path, winners)
        info["grid"] = [r.record() for r in rows]
        info["winners"] = [dict(rule=k, **r.record()) for k, r in winners.items()]
        info["sha256"] = digest(path)
    info["timing"] = timer.finish()
    tmp = stat.with_suffix(".stage.json")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    tmp.replace(stat)
    result = restore(book, h)
    print(
        "ready",
        book,
        h,
        len(rows),
        len(winners),
        round(result["timing"][-1]["seconds"], 3),
        round(result["timing"][-1]["cpu"], 3),
        flush=True,
    )
    return result


def verify_sources():
    import csv

    from src.data import RESULTS
    from src.tangent_data import path

    with (RESULTS / "rays_inputs.csv").open() as stream:
        hashes = {r["name"]: r["sha256"] for r in csv.DictReader(stream)}
    files = [archive(book, key) for key in ("k", "v") for book in VOLUMES] + [
        path(b, "q") for b in ("glass", "wild")
    ]
    for item in files:
        if digest(item) != hashes[item.name]:
            raise ArithmeticError(f"Changed input {item.name}")


def main():
    if sys.argv[1:] not in (["pilot"], ["all"], ["check"]):
        raise ValueError("Choose pilot, all or check")
    torch.set_num_threads(1)
    verify_sources()
    if sys.argv[1] == "pilot":
        fit(VOLUMES[0], 0)
        return
    tables = {name: [] for name in ("heads", "grid", "winners", "timing")}
    for book in VOLUMES:
        for h in range(HEADS):
            data = fit(book, h) if sys.argv[1] == "all" else restore(book, h)
            for name in ("grid", "winners", "timing"):
                tables[name].extend(dict(book=book, head=h, **row) for row in data.pop(name))
            tables["heads"].append({k: v for k, v in data.items() if k != "code"})
    for name, rows in tables.items():
        write("rays_" + name, rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
