"""Write the training-only conditional path record from the frozen count reader."""

from time import perf_counter

import mlx.core as mx
import numpy as np

from src.edge_data import digest
from src.pupil_data import HOME, TEACH, Memory, training
from src.tally_data import encode
from src.tally_io import identity, infer, reload, weights
from src.tally_model import base
from src.vertex_study import verify

from .common import write
from .tally_select import checks, frozen, model_ids


def guard():
    for k in ("PLAN", "LEARN", "LAW", "CPU", "FIT-CODE", "GPU"):
        verify(f"PUPIL-{k}.sha256")
    checks()


def model():
    d = frozen()["count12"]
    if (d.epoch, d.temperature, d.fee, d.trust, d.head, d.null) != (4, 1.0, 0.0, 0.75, 1.5, 2.0):
        raise ValueError("Teacher operating point changed")
    return model_ids()[4]


def main():
    guard()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(192 * 1024**2)
    HOME.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    data = training(False)
    inputs = [encode(r.x) for r in data]
    if digest(weights(4)) != model():
        raise ValueError("Teacher changed")
    untuned, table = base()
    teacher = reload(weights(4), untuned)
    del untuned
    mx.eval(teacher)
    print("ready", len(data), round(perf_counter() - start, 3), flush=True)
    clock = perf_counter()
    ptr, full, heads, tokens = infer(teacher, table, inputs)
    duration = perf_counter() - clock
    peak = mx.get_peak_memory()
    print("completed", len(data), tokens, round(duration, 3), flush=True)
    del teacher, table, inputs
    mx.clear_cache()
    memory = Memory.from_scores(ptr, full[-1], heads[-1])
    memory.write(TEACH, data, model())
    saved = Memory.load(TEACH, data, model())
    if not all(np.array_equal(v, getattr(saved, k)) for k, v in vars(memory).items()):
        raise ArithmeticError("Changed values in storage")
    row = dict(
        n=len(data),
        words=int(ptr[-1]),
        pieces=tokens,
        predict_seconds=duration,
        total_seconds=perf_counter() - start,
        peak_active_bytes=peak,
        mean_empty=memory.prior[:, 0].mean(),
        mean_entropy=memory.entropy.mean(),
        size=TEACH.stat().st_size,
        teacher=model(),
        inventory=identity(data),
        sha256=digest(TEACH),
    )
    write("pupil_teacher", [row])
    print("teacher", row, flush=True)


if __name__ == "__main__":
    main()
