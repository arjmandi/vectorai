"""Train the baseline, ordinary path student or worst-count student and lock their outputs."""

import argparse
import csv
from time import perf_counter

import mlx.core as mx
import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.pupil_data import (
    HOME,
    SEED,
    STAGES,
    TEACH,
    Memory,
    outputs,
    package,
    queries,
    training,
    weights,
    words,
)
from src.pupil_law import MODES
from src.pupil_model import base, infer
from src.pupil_optim import LIMIT, Fit, checkpoint, reload, restore, snapshot
from src.tally_data import divide, ordering
from src.tally_io import identity, store
from src.tally_optim import EPOCHS, ROWS
from src.vertex_study import verify

from .common import write
from .pupil_teacher import guard, model

NAMES = ("joint", "conditional", "count", "teacher_path", "teacher_kl", "teacher_head", "worst")


def table(suffix):
    with (RESULTS / f"pupil_{suffix}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def get_teacher(kind, data):
    if kind == "hard":
        return None, "unused"
    verify("PUPIL-TEACHER.sha256")
    (r,) = table("teacher")
    if r["sha256"] != digest(TEACH) or r["teacher"] != model():
        raise ValueError("Check teacher record")
    return Memory.load(TEACH, data, r["teacher"]), r["sha256"]


def observe(split, kind, epoch, w, table, data, inputs):
    begin = perf_counter()
    ptr, values, h, padded = infer(w, table, inputs)
    duration = perf_counter() - begin
    path = outputs(split, kind, epoch)
    source = digest(weights(kind, epoch))
    checksum = store(path, data, identity(data), source, ptr, values, h)
    return dict(
        observed=split,
        requests=len(data),
        words=int(ptr[-1]),
        model_bytes=weights(kind, epoch).stat().st_size,
        min_score=float(values.min()),
        max_score=float(values.max()),
        min_head=float(h.min()),
        max_head=float(h.max()),
        eval_tokens=padded,
        eval_seconds=duration,
        model_hash=source,
        output_hash=checksum,
    )


def epoch_fit(state, frozen, data, inputs, kind, teacher, epoch, pilot):
    groups = ordering(inputs, SEED + epoch, ROWS)
    total = EPOCHS * len(groups)
    if state.step != (epoch - 1) * len(groups):
        raise ValueError("Check step number")
    if pilot:
        groups = [*groups[:4], [max(range(len(inputs)), key=lambda i: len(inputs[i].owner))]]
    begin = perf_counter()
    count = spent = retries = micro = 0
    loss = 0.0
    norms = []
    terms = np.zeros((len(STAGES), len(NAMES)))
    for j, g in enumerate(groups, 1):
        a = []
        for part in divide(inputs, g, LIMIT):
            rows = package([inputs[i] for i in part], [data[i] for i in part])
            rec = None if teacher is None else teacher.select(part, rows[6])
            a.append((rows, rec, kind))
        jobs = sum(v[0].size for v, _, _ in a)
        y, h, grad, attempt = state.train(frozen, a, total)
        count += len(g)
        micro += len(a)
        spent += jobs * attempt
        retries += attempt - 1
        loss += y * len(g)
        norms.append(grad)
        terms += np.asarray(h) * len(g)
        if pilot or j in (1, 5, 20) or j % 100 == 0 or j == len(groups):
            print(
                "step",
                kind,
                epoch,
                j,
                len(groups),
                round(perf_counter() - begin, 3),
                spent,
                round(y, 4),
                round(grad, 5),
                state.scale,
                retries,
                round(mx.get_peak_memory() / 1e9, 3),
                flush=True,
            )
    time = perf_counter() - begin
    if not pilot and count != len(data):
        raise ArithmeticError("Lost a request")
    fields = {
        f"{k}_{n}": v
        for n, row in zip(STAGES, terms / count, strict=True)
        for k, v in zip(NAMES, row, strict=True)
    }
    return dict(
        kind=kind,
        epoch=epoch,
        fit=count,
        updates=len(groups),
        micro=micro,
        tokens=spent,
        seconds=time,
        seed=SEED,
        loss=loss / count,
        mean_grad=np.mean(norms),
        max_grad=max(norms),
        scale=state.scale,
        retries=retries,
        peak_active_bytes=mx.get_peak_memory(),
        **fields,
    )


def resume(path, w, inventory, kind):
    state, history = restore(path, w, inventory)
    for n, row in enumerate(history, 1):
        if (
            row["kind"] != kind
            or row["epoch"] != n
            or row["model_hash"] != digest(weights(kind, n))
            or row["output_hash"] != digest(outputs("reserve", kind, n))
        ):
            raise ArithmeticError("Earlier output changed")
    if state.step != sum(r["updates"] for r in history) or not 1 <= len(history) < 4:
        raise ArithmeticError("Wrong length of earlier fit")
    return state, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=MODES)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    kind = args.kind
    guard()
    if not args.pilot:
        verify("PUPIL-PILOT.sha256")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(192 * 1024**2)
    HOME.mkdir(exist_ok=True, parents=True)
    data = training(True)
    teacher, source = get_teacher(kind, data)
    reserve = queries("reserve")
    enc = words(data)
    other = words(reserve)
    w, frozen = base()
    inventory = [kind, identity(data), identity(reserve), source]
    path = HOME / f"{kind}-resume.safetensors"
    print("ready", len(data), len(reserve), *inventory, flush=True)
    if path.exists() and not args.pilot:
        state, history = resume(path, w, inventory, kind)
        print("resume", state.step, len(history), flush=True)
    else:
        state, history = Fit.initial(w), []
    del w
    mx.eval(state.first, state.second)
    for epoch in range(len(history) + 1, EPOCHS + 1):
        trace = epoch_fit(state, frozen, data, enc, kind, teacher, epoch, args.pilot)
        if args.pilot:
            write(f"pupil_pilot_{kind}", [trace])
            return
        dest = weights(kind, epoch)
        snapshot(dest, state.w, kind, epoch)
        packed = reload(dest, state.w, kind, epoch)
        trace.update(observe("reserve", kind, epoch, packed, frozen, reserve, other))
        del packed
        history.append(trace)
        write(f"pupil_fit_{kind}", history)
        print(
            "end",
            kind,
            epoch,
            trace["loss"],
            trace["seconds"],
            trace["peak_active_bytes"],
            flush=True,
        )
        if epoch != EPOCHS:
            saved = checkpoint(path, state, history, inventory)
            print("resume-saved", int(saved), flush=True)
        mx.clear_cache()
    if len(history) != EPOCHS:
        raise ArithmeticError("Incomplete fit")
    if path.exists():
        path.unlink()
    print("finished", kind, len(history), state.step, flush=True)


if __name__ == "__main__":
    main()
