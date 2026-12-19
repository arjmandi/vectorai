"""Check the model against a direct DeBERTa encoder and both published trained heads."""

import sys
import time

import mlx.core as mx
import numpy as np

from src.beam import ROOT, Beam

from .common import write


def parity(cpu=False):
    if cpu:
        mx.set_default_device(mx.cpu)
    v = np.load(ROOT / "reference.npz")
    rows = []
    for dtype in [mx.float32, mx.float16]:
        a = Beam(dtype)
        for i in range(4):
            ids = v[f"ids{i}"].astype("i4")
            mask = v[f"mask{i}"]
            t = time.perf_counter()
            u = a.state(mx.array(ids), mx.array(mask))
            x = np.array(a.projects(u)).astype("d")
            y = np.array(u).astype("d")
            z = v[f"state{i}"]
            err = np.max(abs(x - v[f"logits{i}"]))
            rows.append(
                dict(
                    dtype=str(dtype),
                    width=ids.shape[1],
                    logit_max=err,
                    state_relative=np.linalg.norm(y - z) / np.linalg.norm(z),
                    sec=time.perf_counter() - t,
                )
            )
            print(rows[-1], flush=True)
            assert np.isfinite(err) and err < (0.002 if dtype == mx.float32 else 0.5)
        del a
        mx.clear_cache()
    if not cpu:
        write("beam_parity", rows)


if __name__ == "__main__":
    parity("--cpu" in sys.argv)
