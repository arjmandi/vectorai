"""Save proposals without reading verifier outputs or test grades."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from src.beacon import require, visible_only
from src.data import CACHE
from src.iris import orders, propose
from src.margin import plan
from src.margin_fit import Forecast
from src.nearby_model import Models
from src.velocity_store import check_seals

from .common import write
from .nearby_data import BANK, shrink, subset
from .value_data import archive

PANELS = ("check", "test", "adv")
HOME = CACHE / "iris"


def digest(*values):
    h = sha256()
    for x in values:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def read(panel):
    require(panel in PANELS, "Wrong panel")
    with np.load(archive(panel, "input")) as raw:
        y = visible_only(raw)
        rows = raw["rows"]
    return y, rows, subset(panel, y)


def first(panel, rows, y, streams, order):
    with np.load(BANK / f"{panel}_posterior_main.npz") as f:
        require(np.array_equal(f["ids"][rows], streams.addresses), "Changed address list")
        x, p = shrink(f["logit"], f["ptr"], rows * 8 + order)
    return plan(y, x, p, np.arange(len(order)) * 8 + order)


def serve(panel, model, spatial):
    y, rows, streams = read(panel)
    estimates = model.observe(y, streams)
    ranking = orders(y, estimates.values["source"]).astype(np.int8)
    leader = ranking[2, :, 0]
    cuts = first(panel, rows, y, streams, leader)
    t = perf_counter()
    actions, receipts = propose(spatial, cuts, estimates.sites)
    secs = perf_counter() - t
    record = dict(ranking=ranking, actions=actions, spans=cuts.spans, fees=cuts.paid)
    file = HOME / (panel + ".npz")
    np.savez(file, **record)
    with np.load(file) as s:
        require(all(np.array_equal(z, s[k]) for k, z in record.items()), "Receipt changed")
    print(panel, len(leader), secs, flush=True)
    stats = dict(
        panel=panel,
        n=len(leader),
        seconds=secs,
        observed=digest(*y.values(), cuts.support, estimates.values["source"]),
        orders=digest(*record.values()),
    )
    return stats, [dict(panel=panel, **r) for r in receipts]


def main():
    check_seals(
        "MARGIN-PLAN",
        "MARGIN-FIT",
        "MARGIN-FIT-CODE",
        "IRIS-PLAN",
        "IRIS-SERVICE-CODE",
        "NEARBY-FIT",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    model = Models("bag", ("source",))
    spatial = Forecast()
    rows = []
    records = []
    for panel in PANELS:
        info, r = serve(panel, model, spatial)
        rows.append(info)
        records.extend(r)
    write("iris_service", rows)
    write("iris_actions", records)


if __name__ == "__main__":
    main()
