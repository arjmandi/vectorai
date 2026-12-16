"""Train a single three-exit question reader, with reserve observation after each epoch."""

import argparse
from time import perf_counter

import mlx.core as mx
import numpy as np

from src.edge_data import digest
from src.enumeration import records
from src.tally_data import HOME, STAGES, batch, divide, ordering
from src.tally_io import (
    identity,
    infer,
    predictions,
    reload,
    resume_load,
    resume_store,
    snapshot,
    store,
    weights,
)
from src.tally_model import SEED, base
from src.tally_optim import EPOCHS, LIMIT, ROWS, State
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source
from .tally_inputs import inputs


def observe(split, epoch, w, frozen, data, enc):
    model = digest(weights(epoch))
    begin = perf_counter()
    ptr, values, h, padded = infer(w, frozen, enc)
    elapsed = perf_counter() - begin
    path = predictions(split, epoch)
    checksum = store(path, data, identity(data), model, ptr, values, h)
    return dict(
        observed=split,
        requests=len(data),
        words=int(ptr[-1]),
        model_bytes=weights(epoch).stat().st_size,
        min_score=float(values.min()),
        max_score=float(values.max()),
        min_head=float(h.min()),
        max_head=float(h.max()),
        eval_tokens=padded,
        eval_seconds=elapsed,
        model_hash=model,
        output_hash=checksum,
    )


def epoch_fit(state, frozen, data, enc, epoch, pilot=False):
    chunks = ordering(enc, SEED + epoch, ROWS)
    total = EPOCHS * len(chunks)
    if state.step != (epoch - 1) * len(chunks):
        raise ValueError("Check restart step")
    if pilot:
        # Include the longest document and a range of ordinary shapes. Discard these updates.
        longest = max(range(len(enc)), key=lambda i: len(enc[i].owner))
        chunks = [*chunks[:4], [longest]]
    begin = perf_counter()
    count = 0
    spent = 0
    retry = 0
    micro = 0
    costs = []
    norms = []
    terms = np.zeros((len(STAGES), 3))
    for j, g in enumerate(chunks, 1):
        a = []
        for part in divide(enc, g, LIMIT):
            a.append(batch([enc[i] for i in part], [data[i] for i in part]))
        paid = sum(v.ids.size for v in a)
        loss, h, grad, attempt = state.train(frozen, a, total)
        count += len(g)
        micro += len(a)
        spent += paid * attempt
        retry += attempt - 1
        costs.append(loss * len(g))
        norms.append(grad)
        terms += np.asarray(h) * len(g)
        if pilot or j in (1, 5, 20) or j % 40 == 0 or j == len(chunks):
            print(
                "step",
                epoch,
                j,
                len(chunks),
                round(perf_counter() - begin, 3),
                spent,
                round(loss, 4),
                round(grad, 5),
                state.scale,
                retry,
                round(mx.get_peak_memory() / 1e9, 3),
                flush=True,
            )
    time = perf_counter() - begin
    if not pilot and count != len(data):
        raise ArithmeticError("Lost a request")
    fields = {}
    for k, row in zip(STAGES, terms / count, strict=True):
        fields.update(
            {
                f"{name}_{k}": float(value)
                for name, value in zip(("joint", "conditional", "count"), row, strict=True)
            }
        )
    return dict(
        epoch=epoch,
        fit=count,
        updates=len(chunks),
        micro=micro,
        tokens=spent,
        seconds=time,
        seed=SEED,
        loss=float(sum(costs) / count),
        mean_grad=float(np.mean(norms)),
        max_grad=float(np.max(norms)),
        scale=state.scale,
        retries=retry,
        peak_active_bytes=mx.get_peak_memory(),
        **fields,
    )


def restore_trace(path, w, inventory):
    state, history = resume_load(path, w, inventory)
    for epoch, row in enumerate(history, 1):
        if (
            row["epoch"] != epoch
            or digest(weights(epoch)) != row["model_hash"]
            or digest(predictions("reserve", epoch)) != row["output_hash"]
        ):
            raise ArithmeticError("Saved history does not match local outputs")
    if state.step != sum(row["updates"] for row in history):
        raise ArithmeticError("Wrong saved progression")
    return state, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(320 * 1024**2)
    for link in ("PLAN", "SIZES", "CPU", "LEARN", "GPU", "BASE"):
        verify(f"TALLY-{link}.sha256")
    if not args.pilot:
        verify("TALLY-PILOT.sha256")
    check_source("MultiSpanQA_expand_data.zip")
    data = [r for r in records("train") if not r.x.held]
    reserve = [r for r in records("train", labeled=False) if r.x.held]
    if (len(data), len(reserve)) != (14116, 1574):
        raise ArithmeticError("Unexpected split")
    enc = inputs(data)
    other = inputs(reserve)
    w, frozen = base()
    inventory = [identity(data), identity(reserve)]
    path = HOME / "state.safetensors"
    HOME.mkdir(exist_ok=True, parents=True)
    print("inventory", len(data), len(reserve), *inventory, flush=True)
    if path.exists() and not args.pilot:
        state, history = restore_trace(path, w, inventory)
        print("resume", state.step, len(history), flush=True)
    else:
        state, history = State.initial(w), []
    del w
    mx.eval(state.first, state.second)
    for epoch in range(1 + len(history), EPOCHS + 1):
        trace = epoch_fit(state, frozen, data, enc, epoch, args.pilot)
        if args.pilot:
            write("tally_pilot", [trace])
            return
        model = weights(epoch)
        snapshot(model, state.w)
        packed = reload(model, state.w)
        trace.update(observe("reserve", epoch, packed, frozen, reserve, other))
        del packed
        history.append(trace)
        write("tally_fit", history)
        print(
            "end",
            epoch,
            "loss",
            trace["loss"],
            "time",
            trace["seconds"],
            "peak",
            trace["peak_active_bytes"],
            flush=True,
        )
        if epoch != EPOCHS:
            saved = resume_store(path, state, history, inventory)
            print("resume-saved", int(saved), flush=True)
        mx.clear_cache()
    if len(history) != EPOCHS:
        raise ArithmeticError("Incomplete fit")
    if path.exists():
        path.unlink()
    print("finished", len(history), state.step, flush=True)


if __name__ == "__main__":
    main()
