"""Check position rotations against the actual MLX primitive by type and device."""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from src.petal_device import basis, rotate
from src.velocity_store import check_seals

FILE = Path(__file__).resolve().parents[1] / "results" / "petal_rotations.csv"


def test(device, base):
    mx.set_default_device(device)

    def rope(x):
        return mx.fast.rope(x, 128, traditional=False, base=base, scale=1.0, offset=0)

    layer = SimpleNamespace(self_attn=SimpleNamespace(rope=rope))
    rng = np.random.default_rng(86432)
    pos = np.r_[np.arange(512), rng.integers(512, size=31)].astype("i")
    x = mx.array(rng.standard_normal((1, 2, 512, 128)).astype("f"))
    for dtype, name in [(mx.bfloat16, "bf16"), (mx.float16, "fp16"), (mx.float32, "fp32")]:
        v = x.astype(dtype)
        h = v[0].transpose(1, 0, 2)[mx.array(pos)]
        reference = rope(v)[0].transpose(1, 0, 2)[mx.array(pos)]
        for kind, used in [("native", dtype), ("float", mx.float32)]:
            approx = rotate(h, basis(layer, pos, used))
            error = mx.abs(approx.astype(mx.float32) - reference.astype(mx.float32))
            mx.eval(error)
            yield dict(
                device="cpu" if device == mx.cpu else "gpu",
                base=int(base),
                activation=name,
                basis=kind,
                chosen=int(kind == ("native" if device == mx.cpu else "float")),
                n=error.size,
                changed=int(mx.sum(error != 0).item()),
                maximum=float(mx.max(error).item()),
                mean=float(mx.mean(error).item()),
            )


def main(action):
    check_seals("PETAL-PLAN", "PETAL-CORE", "PETAL-ROTATION-CODE")
    mx.set_cache_limit(160 * 1024**2)
    rows = [r for d in (mx.cpu, mx.gpu) for b in (1e6, 5e6) for r in test(d, b)]
    if not all(r["maximum"] <= 0.03125 for r in rows if r["chosen"]):
        raise ArithmeticError("Rotation outside check range")
    if action == "export":
        with FILE.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    elif action != "verify":
        raise ValueError(action)
    with FILE.open() as f:
        for a, b in zip(csv.DictReader(f), rows, strict=True):
            for k, v in b.items():
                if a[k] != str(v) and not (k == "mean" and abs(float(a[k]) - v) < 1e-8):
                    raise ArithmeticError("The installed primitive differs")
    print("verified", action, len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
