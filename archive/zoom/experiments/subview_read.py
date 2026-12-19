"""Score offers without opening references. Write all results before policy evaluation."""

import sys
import time

import numpy as np
import torch

from src.data import OUT
from src.subview_net import READOUT
from src.subview_offer import proposals

from .common import write
from .edit_build import features, get
from .ladder_data import NEW, VALID
from .subview_build import AREA
from .subview_data import parts
from .subview_fit import FITS, SEEDS, batch, restore

SETTINGS = OUT / "subview-policy.json"
RULES = tuple(f"{k}.{m}" for k in FITS for m in READOUT)
LEAD = "paths.balanced"


def pool(group):
    if group == "dev":
        return VALID
    if group == "remaining":
        return parts()
    if group == "older":
        return NEW
    raise ValueError("Check evaluation group")


def output(p, i):
    return AREA / f"prediction-{p}-{i}.npz"


class Family:
    def __init__(self):
        self.readers = {(fit, seed): restore(fit, seed) for fit in FITS for seed in SEEDS}

    @torch.inference_mode()
    def evaluate(self, doc, obs, row, diagnostic):
        begin = time.perf_counter()
        offers = [proposals(doc, obs, row, j) for j in range(3)]
        inputs = [batch([x.arrays()], training=False) for x in offers]
        cost = {"inputs": time.perf_counter() - begin}
        result = {}
        for fit in FITS:
            t = time.perf_counter()
            for seed in SEEDS:
                z = self.readers[fit, seed]
                for j, q in enumerate(inputs):
                    a = z(q)
                    label = f"{fit}."
                    for m in READOUT:
                        result[f"{label}{m}.{seed}_{j}"] = a[m].numpy().astype("d")
                    if diagnostic:
                        for k in ("h", "d"):
                            key = f"{label}{k}_{j}"
                            result[key] = result.get(key, 0.0) + a[k].numpy() * (1 / len(SEEDS))
            cost[fit] = time.perf_counter() - t
        for j in range(3):
            for name in RULES:
                v = np.mean([result[f"{name}.{s}_{j}"] for s in SEEDS], axis=0)
                if (
                    v.shape != (len(row.views[j]),)
                    or not np.isfinite(v).all()
                    or v.min() < 0
                    or v.max() > 1
                ):
                    raise ArithmeticError("Invalid prediction")
                result[f"{name}_{j}"] = v
        return result, cost


def run(group):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if group != "dev" and not SETTINGS.exists():
        raise ValueError("Select before requesting new scores")
    begin = time.perf_counter()
    family = Family()
    setup = time.perf_counter() - begin
    stats = []
    for p in pool(group):
        for doc, obs in features(p):
            row = get(p, doc.i, True)
            result, cost = family.evaluate(doc, obs, row, group != "dev")
            target = output(p, doc.i)
            temp = target.with_suffix(".writing.npz")
            np.savez(temp, identifier=doc.identifier, **result)
            temp.replace(target)
            stats.append(
                dict(
                    part=p,
                    index=doc.i,
                    id=doc.identifier,
                    vertices=sum(row.paths.size),
                    feasible=row.paths.count,
                    setup=setup if len(stats) == 0 else 0,
                    **cost,
                    bytes=target.stat().st_size,
                )
            )
            if doc.i % 120 == 0:
                print(
                    group, p, doc.i, len(stats), round(time.perf_counter() - begin, 3), flush=True
                )
        write("subview_read_" + group, stats)
    print(group, len(stats), round(time.perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
