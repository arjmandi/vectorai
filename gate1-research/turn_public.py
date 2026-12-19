"""Calibrated public integer plane geometry. The projection coefficients are writer-only."""

import json
from time import perf_counter as clock

import numpy as np
from drop_planes import angles, inputs
from surface_fit import CACHE, ROOT
from turn_planes import GAINS, constants, table

from common import digest, save_json, verify

BANK = CACHE / "turn-centers.npz"
PROJECTION = CACHE / "turn-basis.npz"
SPEC = ROOT / "turn-public.json"


def assets():
    spec = json.loads(SPEC.read_text())
    out = {}
    for path in (BANK, PROJECTION):
        with np.load(verify(path, spec[path.name]["sha256"]), allow_pickle=False) as t:
            out.update(dict(t))
    return out


def main():
    _, p, d = inputs()
    t = clock()
    q = angles(p, d, 1.0)
    centers = constants(q)["centers"]
    np.savez(BANK, centers=centers, **{f"cdf{k}": table(k) for k in GAINS})
    np.savez(PROJECTION, basis=q["basis"])
    costs = {
        src.name: dict(bytes=src.stat().st_size, sha256=digest(src)) for src in (BANK, PROJECTION)
    }
    costs.update(elapsed_s=clock() - t)
    save_json(SPEC, costs)
    print(costs, flush=True)


if __name__ == "__main__":
    main()
