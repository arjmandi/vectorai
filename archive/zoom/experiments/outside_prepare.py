"""Obtain the same quantized address signals and short windows for every trained reader."""

import argparse
from time import perf_counter

import mlx.core as mx
import numpy as np

from src import aperture
from src.data import OUT
from src.edge_data import digest
from src.outside_data import FIT, HOME, WIDTHS, Frame, Text, placement, pointer
from src.outside_set import prepared, selectors, source, supervision

from .common import write

HEAD = "14172ad78030ed6dfed1eef18d49c7cb61a716eb5a49790dd938d6e3cf96ba70"


def read(head, name, side):
    with np.load(source(name, side)) as f:
        ids, ptr, slots, pooled = f["ids"], f["ptr"], f["slots"], f["pooled"]
        if side == "query":
            return aperture.Source(ptr, ids, slots, mx.array(f["x"]), pooled, f["cls"])
        data = mx.array(f["x"])
    # Match the int8 + fp16 scale used in the live index.
    values = np.array(head.document(data))
    del data
    scale = np.maximum(0.0001, abs(values).max(axis=1, keepdims=True)).astype("f") / 127
    raw = np.round(values / scale).clip(-127, 127).astype("i1")
    scale = scale.astype("f2")
    code = mx.array(raw).astype(mx.float16) * mx.array(scale)
    mx.eval(code)
    return aperture.Source(ptr, ids, slots, code, pooled), raw, scale


def produce(name, head, limit=0, cpu=False):
    before = perf_counter()
    rows, pairs = selectors(name)
    if limit:
        rows, pairs = rows[:limit], pairs[:limit]
    q = read(head, name, "query")
    d, raw, scale = read(head, name, "doc")
    # Keep the query's index in the original article partition for later scoring.
    qptr = pointer(q.length[rows])
    idx = np.arange(qptr[-1]) + np.repeat(q.ptr[rows] - qptr[:-1], np.diff(qptr))
    short = aperture.Source(
        qptr,
        q.token[idx],
        q.spans[idx],
        mx.take(q.code, mx.array(idx.astype("i")), axis=0),
        q.pooled[rows],
        q.ref[rows],
    )
    anchor, values = aperture.predict(head, short, d, pairs, full=True)
    logits = np.concatenate(values).astype("f2")
    del values
    pointed = perf_counter()
    frame = Frame(
        Text(q.token, q.ptr),
        Text(d.token, d.ptr),
        np.repeat(rows, pairs.shape[1]),
        pairs.ravel(),
        pointer(d.length[pairs.ravel()]),
    )
    starts = placement(frame, logits)
    clipped = 0
    hard = 0
    widths = {}
    if name in FIT and not limit:
        count, _, y, ok = supervision(name, rows, pairs)
        clipped = int((count - 1 < d.length[pairs.ravel()]).sum())
        hard = int(ok[::2].sum())
        for col, cap in enumerate(WIDTHS):
            s = starts[::2, col]
            widths[f"retained{cap}"] = int(((s <= y[::2, 0]) & (y[::2, 1] < s + cap)).sum())
    else:
        widths = {f"retained{cap}": -1 for cap in WIDTHS}
    end = perf_counter()
    path = prepared(name, cpu)
    checksum = ""
    if not limit:
        temp = path.with_suffix(".stage.npz")
        np.savez(
            temp,
            rows=rows,
            pairs=pairs,
            head=anchor,
            code=raw,
            scale=scale,
            logits=logits,
            starts=starts,
        )
        temp.replace(path)
        checksum = digest(path)
    return dict(
        panel=name,
        rows=len(rows),
        pairs=pairs.size,
        words=len(logits),
        indexed=len(raw),
        clipped=clipped,
        aligned=hard,
        **widths,
        address_s=pointed - before,
        window_s=end - pointed,
        bytes=0 if limit else path.stat().st_size,
        sha256=checksum,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--evaluation", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    HOME.mkdir(parents=True, exist_ok=True)
    if digest(OUT / "aperture-main.safetensors") != HEAD:
        raise ValueError("Reader uses a different address head")
    head = aperture.Head()
    chosen = ("test", "adv") if args.evaluation else (*FIT, "tune", "check")
    if args.cpu and args.evaluation:
        raise ValueError("CPU calibration uses fit only")
    if args.cpu and not args.probe:
        chosen = ("fit",)
    out = []
    for name in chosen:
        row = produce(name, head, limit=80 if args.probe else 0, cpu=args.cpu and not args.probe)
        print(row, flush=True)
        out.append(row)
        mx.clear_cache()
    if not args.probe:
        write(
            "outside_inputs_cpu"
            if args.cpu
            else "outside_evaluation"
            if args.evaluation
            else "outside_inputs",
            out,
        )


if __name__ == "__main__":
    main()
