"""Audit rotary coordinates on exactly the same inputs on CPU and GPU."""

import csv
from importlib.metadata import version

import mlx.core as mx
import numpy as np

from src.folio_data import FOLDER, ROOT
from src.folio_handles import references
from src.orbit_first import activate, query
from src.orbit_law import rotate

from .orbit_device import verify


def data():
    from mlx_lm.utils import load_model

    from experiments.generate import check

    check()
    mx.set_default_device(mx.gpu)
    net, _ = load_model(FOLDER, lazy=True)
    ref = references("train")[0]
    offset = len(ref.open().prefix)
    ids = ref.requests()["tails"][0]
    h = activate(net, ids)
    att = net.layers[0].self_attn
    q = query(att, h)
    k = att.k_norm(att.k_proj(h).reshape(1, len(ids), att.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    rng = np.random.default_rng(998211)
    x = mx.array(rng.standard_normal((1, 1, 1, 128)), dtype=mx.bfloat16)
    repeated = mx.broadcast_to(x, (1, 1, 256, 128))
    if net.args.rope_theta != 5000000 or q.dtype != mx.bfloat16 or k.dtype != mx.bfloat16:
        raise ArithmeticError("Unrecognized first layer")
    return (
        att,
        offset,
        [
            (name, np.array(t.astype(mx.float32)))
            for name, t in (("query", q), ("key", k), ("repeated", repeated))
        ],
    )


def experiment(att, raw, offsets):
    for name, x in raw:
        for start in offsets:
            positions = np.arange(x.shape[-2]) + start
            actual = rotate(x, positions)
            norm = np.linalg.norm(actual)
            for device in ("gpu", "cpu"):
                mx.set_default_device(getattr(mx, device))
                for fmt in ("bfloat16", "float32"):
                    precision = getattr(mx, fmt)
                    y = mx.array(x, dtype=precision)
                    if not np.array_equal(np.array(y.astype(mx.float32)), x):
                        raise ArithmeticError("Input rounding must be identical")
                    out = att.rope(y, offset=start)
                    z = np.array(out.astype(mx.float32))
                    delta = z - actual
                    if (
                        out.dtype != precision
                        or not np.isfinite(z).all()
                        or z.shape != actual.shape
                    ):
                        raise ArithmeticError("Invalid rotation")
                    repeats = np.all(z[:, :, 1:] == z[:, :, :-1], axis=-1)
                    yield dict(
                        source=name,
                        device=device,
                        precision=fmt,
                        start=start,
                        length=x.shape[-2],
                        relative=float(np.linalg.norm(delta) / norm),
                        absmax=float(np.abs(delta).max()),
                        coincident=int(repeats.sum()),
                        pairs=int(repeats.size),
                        mlx=version("mlx"),
                    )


def main():
    for k in ("ORBIT-DEVICE-PLAN", "ORBIT-ANGLE-CODE", "FOLIO-INPUTS"):
        verify(k + ".sha256")
    att, n, inputs = data()
    offsets = sorted(
        {
            0,
            32,
            128,
            255,
            256,
            257,
            512,
            1024,
            2048,
            4096,
            n,
            8192,
            16384,
            65536,
            262144 - 256,
            1048576,
        }
    )
    rows = list(experiment(att, inputs, offsets))
    with (ROOT / "results/orbit_angles.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for keyed in ("query", "key", "repeated"):
        for dev in ("cpu", "gpu"):
            group = [
                r for r in rows if r["source"] == keyed and r["device"] == dev and r["start"] == n
            ]
            print(keyed, dev, *(float(r["relative"]) for r in group), flush=True)
    for r in rows:
        if (
            r["start"] <= 16384
            and r["device"] == "gpu"
            and (r["relative"] > 0.005 or (r["source"] == "repeated" and r["coincident"]))
        ):
            raise ArithmeticError("Serving rotation requires closer examination")


if __name__ == "__main__":
    main()
