"""Choose an exact preparation schedule on development requests with the answer key absent."""

import hashlib
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from src import fir_device as device
from src import squadshifts_device as base
from src.beacon import require
from src.data import CACHE, key, squad
from src.fir import MODES, WRITERS, select
from src.gather import Map
from src.native import extension
from src.queue_live import now
from src.velocity_store import check_seals

from .common import write


def queries(pilot):
    data = squad("tune")
    order = sorted(range(len(data.ids)), key=lambda i: key("fir." + data.ids[i]))
    chosen = list(dict.fromkeys(data.queries[i] for i in order))
    n = 157 if pilot else 2048
    require(len(chosen) >= n + 16, "Not enough requests")
    return data.docs[:60] if pilot else data.docs, chosen[:n], chosen[-16:]


def order(modes, rng, repeats):
    start = list(rng.permutation(list(modes)))
    for r in range(repeats):
        k = r % len(start)
        for i, mode in enumerate(start[k:] + start[:k]):
            yield r + 1, i + 1, str(mode)


def signature(a):
    t = np.ascontiguousarray(a)
    h = hashlib.sha256(str((t.dtype.str, t.shape)).encode())
    h.update(memoryview(t))
    return h.hexdigest()


def index(folder):
    record = {}
    for name in base.FILES:
        if name.endswith(".npy"):
            record[name] = signature(np.load(folder / name))
        else:
            with np.load(folder / name) as f:
                for k in f.files:
                    record[name + "." + k] = signature(f[k])
    return record


def joint(x):
    return hashlib.sha256(repr(sorted(x.items())).encode()).hexdigest()


def measure(docs, asks, warm, home, pilot):
    rng = np.random.default_rng(873142)
    rounds = 1 if pilot else 3
    writer = []
    reader = []
    matches = []
    nets = base.models()
    projection = Map()
    extension("fir")
    extension("gather")
    a, b, _ = device.create(home / "warm", nets, docs[:32], "overlap")
    for mode in ("serial", "parallel", "overlap3"):
        device.run(a, b, warm, projection, mode)
    mx.synchronize()
    del a, b
    control = None
    for run, slot, method in order(WRITERS, rng, rounds):
        folder = home / "trial"
        a, b, meta = device.create(folder, nets, docs, method)
        h = index(folder)
        for name in base.FILES:
            (folder / name).unlink()
        folder.rmdir()
        row = dict(
            writer=method, run=run, slot=slot, seconds=meta["setup"], **meta, sha256=joint(h)
        )
        print("write", method, run, row["seconds"], row["sha256"][:12], flush=True)
        writer.append(row)
        if method == "serial" and control is None:
            control = (a, b)
        del a, b
    ref = next(r["sha256"] for r in writer if r["writer"] == "serial")
    for row in writer:
        row["equal"] = int(row["sha256"] == ref)
    # Prepare a numerical reference before varying the order. Full inputs are recomputed
    # inside every time interval, including the serial runs. No scores are reused.
    reference = device.run(*control, asks, projection, "serial").arrays()
    expected = {k: signature(v) for k, v in reference.items()}
    for run, slot, mode in order(MODES, rng, rounds):
        t = now()
        prepared = device.run(*control, asks, projection, mode)
        elapsed = now() - t
        z = prepared.arrays()
        require(set(z) == set(expected), "Missing comparison output")
        actual = {k: signature(v) for k, v in z.items()}
        for k in sorted(actual):
            x, y = z[k], reference[k]
            require(x.shape == y.shape and x.dtype == y.dtype, "Different layout")
            same = expected[k] == actual[k]
            matches.append(
                dict(
                    mode=mode,
                    run=run,
                    field=k,
                    values=y.size,
                    equal=int(same),
                    changed=0 if same else int(np.count_nonzero(x != y)),
                    maximum=0.0 if same else float(np.max(np.abs(x.astype(float) - y))),
                    sha256=actual[k],
                )
            )
        row = dict(
            reader=mode,
            run=run,
            slot=slot,
            n=len(asks),
            pairs=8 * len(asks),
            seconds=elapsed,
            equal=int(actual == expected),
            fields=len(actual),
            values=sum(v.size for v in z.values()),
            sha256=joint(actual),
        )
        reader.append(row)
        print("read", mode, run, len(asks), row["equal"], elapsed, row["sha256"][:12], flush=True)
        del prepared, z
    require(
        all(row["equal"] for row in reader if row["reader"] == "serial")
        and all(row["equal"] for row in writer if row["writer"] == "serial"),
        "Failed to repeat reference",
    )
    return writer, reader, matches


def run(pilot):
    check_seals(
        "FIR-PLAN",
        "FIR-CORE",
        "FIR-DEVICE",
        "FIR-TIME-CODE",
        "QUEUE-LIVE-BUDGET",
        "QUEUE-LIVE-CODE",
    )
    if not pilot:
        check_seals("FIR-PILOT")
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="fir-") as root:
        writer, reader, matches = measure(*queries(pilot), Path(root), pilot)
    prefix = "fir_pre_" if pilot else "fir_"
    for tag, rows in [("write", writer), ("prepare", reader), ("equal", matches)]:
        write(prefix + tag, rows)
    if not pilot:
        selected = select(writer, WRITERS, "writer") + select(reader, MODES, "reader")
        write("fir_choice", selected)
        print(*(r for r in selected if r["chosen"]), flush=True)


if __name__ == "__main__":
    run({"pilot": True, "export": False}[sys.argv[1]])
