"""Confirm held-scoring prerequisites using only the two development versions."""

import numpy as np
from window_basis import frame
from window_data import ROOT
from window_encode import load
from window_fit import prior
from window_head import infer
from window_isolate import worker
from window_static_fit import load_bank
from window_train import deployed
from window_wire import METHODS
from window_write import propose

from common import save_json


def assets():
    h = frame()
    p = prior()
    p.update(center=h["center"], basis=h["basis"])
    return h, p, {m: deployed(m) for m in METHODS}, load_bank()


def main():
    h, p, nets, bank = assets()
    out = {}
    with worker() as reader:
        for v in ("original", "edited"):
            y, meta = load("dev", v)
            out[v] = {}
            for k, blob, info in propose(y, meta["offsets"], h, p, nets, bank):
                result = reader.request(blob)
                t = result["z"]
                value = float(np.sum((t - y) ** 2, dtype=float) / np.sum(y * y, dtype=float))
                if "geometry" in info:
                    np.testing.assert_allclose(value, info["geometry"], atol=1.0e-9)
                f, w = infer(t, h)
                np.testing.assert_array_equal(result["fields"], f)
                np.testing.assert_array_equal(result["slots"], w)
                if info["selected"]:
                    print(
                        v,
                        k,
                        round(np.sqrt(value) * 100, 4),
                        round(info["fit_s"], 3),
                        round(float(result["read_s"]), 3),
                        flush=True,
                    )
                out[v][k] = dict(**info, endpoint=value, read_s=float(result["read_s"]))
            save_json(ROOT / "window-check.json", out)


if __name__ == "__main__":
    main()
