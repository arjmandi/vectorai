"""Only authenticated receipts are used to reconstruct queue observations."""

import numpy as np

from src.beacon import require
from src.conduit_input import WIDTH, Quote
from src.conduit_model import HOME, Forecast
from src.velocity_store import check_seals

from .nearby_data import file_digest
from .reader_replay import records


def observations(panel, y):
    row = next(k for k in records("conduit_openings") if k["panel"] == panel)
    path = HOME / (panel + "-opening.npz")
    require(
        int(row["n"]) == len(y["lengths"])
        and int(row["bytes"]) == path.stat().st_size
        and file_digest(path) == row["sha"]
        and int(row["changed"]) == 0,
        "Unverified opening archive",
    )
    with np.load(path) as a:
        return Quote.load(dict(a), y["lengths"], panel == "tune")


def models():
    check_seals("CONDUIT-FIT-PLAN", "CONDUIT-FIT-CODE", "CONDUIT-FIT")
    require(
        {r["inventory"] for r in records("conduit_fit")} == {file_digest(HOME / "models.json")},
        "Unverified forecasts",
    )
    return {s: Forecast(s) for s in WIDTH}
