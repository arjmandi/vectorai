"""Compare six local readers with the original Torch implementation."""

import sys

import mlx.core as mx
import numpy as np

from src.slim import Slim

from .common import write
from .slim_setup import CANDIDATES, HOME


def run(device):
    if device == "cpu":
        mx.set_default_device(mx.cpu)
    result = []
    for tag in CANDIDATES:
        f = np.load(HOME / tag / "ref.npz")
        for dtype in (mx.float32, mx.float16):
            model = Slim(tag, dtype)
            mask = f["mask"].astype(bool)
            actual = model.predict(f["ids"].astype("i"), f["types"].astype("i"), mask)
            err = np.abs(actual - f["out"])[mask]
            before = np.where(mask[:, :, None], f["out"], -np.inf).argmax(1)
            after = np.where(mask[:, :, None], actual, -np.inf).argmax(1)
            row = dict(
                model=tag,
                dtype=str(dtype),
                device=device,
                max_error=err.max(),
                mean_error=err.mean(),
                tokens=mask.sum(),
                endpoints=before.size,
                changed=np.count_nonzero(before != after),
            )
            print(row, flush=True)
            result.append(row)
            del model
            mx.clear_cache()
    write("slim_parity_" + device, result)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "gpu")
