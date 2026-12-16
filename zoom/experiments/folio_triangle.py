"""Independent finite tests for permitted suffix keys, including unequal source lengths."""

import argparse
import csv
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from src.folio_data import ROOT
from src.folio_mask import causal

from .folio_validate import challenge, synthetic


def unit(prior, active, width, dtype, device):
    # The test uses no attention scores. Each suffix value marks its own position.
    if active > width:
        raise ValueError("Insufficient independent marker channels")
    n = prior + active
    q = mx.zeros((1, 8, active, width), dtype=dtype)
    k = mx.zeros((1, 2, n, width), dtype=dtype)
    v = mx.broadcast_to(
        mx.concatenate(
            [mx.zeros((prior, width), dtype=dtype), mx.eye(width, dtype=dtype)[:active]], axis=0
        )[None, None],
        k.shape,
    )
    visible = np.arange(active)[None, :] <= np.arange(active)[:, None]
    exact = visible / (prior + 1 + np.arange(active)[:, None])
    result = dict(
        device=device,
        bits=(16 if dtype == mx.float16 else 32),
        prior=prior,
        active=active,
        width=width,
    )
    for name, mask in (("shortcut", "causal"), ("fixed", causal(prior, active))):
        y = mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=width**-0.5)
        z = np.asarray(y, dtype=np.float64)[0, :, :, :active]
        err = np.max(abs(z - exact))
        extra = np.where(visible, 0, z)
        used = int(np.count_nonzero(np.any(extra != 0, axis=(0, 2))))
        result.update(
            {
                name + "_wrong_rows": used,
                name + "_extra": float(extra.sum(-1).max()),
                name + "_max": float(err),
            }
        )
        if name == "fixed" and (used or err > 0.001 or not np.isfinite(z).all()):
            raise ArithmeticError(result)
    return result


def before():
    # Recreate the omitted explicit mask. Equivalent for the unweighted calls.
    def implicit(prior, active):
        return None if active == 1 else "causal"

    mx.random.seed(398701)
    with patch("src.folio_cache.causal", implicit), patch("src.folio_reader.causal", implicit):
        return [dict(device="gpu", **v) for d in (64, 128) for v in challenge(synthetic(d), d)]


def write(tag, rows):
    with (ROOT / "results" / ("folio_" + tag + ".csv")).open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", action="store_true")
    args = parser.parse_args()
    if args.prior:
        mx.set_default_device(mx.gpu)
        write("implicit_gpu", before())
    checks = []
    for unit_name in ("cpu", "gpu"):
        mx.set_default_device(getattr(mx, unit_name))
        for dim in (64, 128):
            for dtype in (mx.float32, mx.float16):
                pairs = [
                    (0, 63),
                    (97, 1),
                    (97, 32),
                    (96, 63),
                    (97, 63),
                    (98, 62),
                    (97, 64),
                    (128, 63),
                    (129, 63),
                    (216, 40),
                    (6931, 45),
                ]
                if dim == 128:
                    pairs.extend(
                        [
                            (97, 65),
                            (32, 97),
                            (6250, 102),
                            (7132, 100),
                            (6157, 83),
                            (384, 111),
                            (1024, 73),
                        ]
                    )
                for n, t in pairs:
                    checks.append(unit(n, t, dim, dtype, unit_name))
    write("triangle", checks)
    for device in ("cpu", "gpu"):
        v = [x for x in checks if x["device"] == device]
        for name in ("shortcut", "fixed"):
            print(
                device,
                name,
                len(v),
                sum(x[name + "_wrong_rows"] > 0 for x in v),
                max(x[name + "_extra"] for x in v),
                max(x[name + "_max"] for x in v),
            )


if __name__ == "__main__":
    main()
