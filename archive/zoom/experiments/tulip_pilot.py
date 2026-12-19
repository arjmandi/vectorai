"""Choose no answer. Check all numerical execution paths on the first fitting book."""

import csv
import time

import mlx.core as mx
from mlx_lm.utils import load_model

from src.petal import check
from src.petal_pilot import numerical
from src.tulip import LABELS, MODEL, ROOT, source, weights
from src.velocity_store import check_seals


def read(name):
    with (ROOT / "results" / ("tulip_" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name, items):
    with (ROOT / "results" / ("tulip_" + name + ".csv")).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=items[0])
        w.writeheader()
        w.writerows(items)


def device():
    weights()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(160 * 1024**2)
    mx.random.seed(35216)
    t = time.perf_counter()
    net, c = load_model(MODEL)
    check(len(net.layers) == 28 and net.args.head_dim == 128 and net.args.tie_word_embeddings)
    check(c["quantization"]["bits"] == 4 and c["model_type"] == "qwen3")
    mx.eval(net.parameters())
    mx.synchronize()
    return net, dict(
        seconds=time.perf_counter() - t, model=mx.get_active_memory(), runtime=mx.__version__
    )


def main():
    check_seals(
        "PETAL-PLAN",
        "PETAL-CORE",
        "PETAL-ROTATION",
        "PETAL-CHECKS",
        "TULIP-PLAN",
        "TULIP-INPUT-CODE",
        "TULIP-INPUTS-PILOT",
        "TULIP-PILOT-CODE",
    )
    (r,) = read("inputs_pilot")
    d, rows = source(r["book"], r["sha"], "fine")
    selected = []
    for a, b in zip(d["edges"], d["edges"][1:], strict=False):
        selected.extend([rows[a], rows[(a + b) // 2], rows[b - 1]])
    check(len(selected) == 48)
    net, log = device()
    print(log, flush=True)
    candidates, checks = numerical(net, LABELS, selected, (256, 512, 768, 1024))
    write("pilot", candidates)
    write("sibling", checks)
    print("verified", len(candidates), len(checks), flush=True)


if __name__ == "__main__":
    main()
