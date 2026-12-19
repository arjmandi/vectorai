"""Estimate the correct source with the old answer masked out."""

import gc
import json

import numpy as np

from src.beacon import require
from src.chime_fit import positions
from src.nearby import selected
from src.rescue import VIEWS, responses, sites
from src.rescue_model import HOME, Models
from src.velocity_store import check_seals

from .common import write
from .gather_fit import measures
from .nearby_data import file_digest, training
from .nearby_fit import fit
from .reader_replay import records


def inputs(data, bag, features, v):
    x = sites(data.y, bag, features, v)
    yield "source", x, data.source.ravel()
    r = data.paid_rows
    short = x.reshape(len(bag), 8, -1)[r].reshape(len(r) * 8, -1)
    inp = responses(short, *positions(selected(data.y, r)), data.paid.reshape(-1, 7))
    yield "paid", inp, data.source[r].ravel()


def main():
    check_seals(
        "RESCUE-FIT-PLAN", "RESCUE-FIT-CODE", "GATHER-MODELS", "GATHER-CODE", "NEARBY-FIT-CODE"
    )
    HOME.mkdir(exist_ok=True, parents=True)
    data = training()
    features, stats = measures("tune", data.y, data.streams)
    require(
        stats["record"] == records("gather_prepare")[0]["record"]
        and {r["sample"] for r in records("gather_models")} == {data.digest},
        "Training inputs changed",
    )
    np.save(HOME / "tune.npy", features)
    bag = data.streams.features(data.y, "bag")
    log = []
    values = {}
    for v in VIEWS:
        for target, x, z in inputs(data, bag, features, v):
            k = v + "-" + target
            item = fit(x, z, target, HOME / (k + ".cbm"))
            values[k] = item["sha"]
            log.append(
                dict(
                    view=v,
                    target=target,
                    rows=len(x),
                    features=x.shape[1],
                    sample=data.digest,
                    **item,
                )
            )
            print(v, target, len(x), x.shape[1], round(item["seconds"], 2), flush=True)
            del x, z
            gc.collect()
    path = HOME / "models.json"
    path.write_text(json.dumps(values, sort_keys=True, indent=2) + "\n")
    for v in VIEWS:
        Models(v)
    write("rescue_fit", [dict(**r, inventory=file_digest(path)) for r in log])


if __name__ == "__main__":
    main()
