"""Verify the unpaid archive, then provide forced-location labels only for training or grading."""

from dataclasses import dataclass

import numpy as np

from src.beacon import locate, require
from src.beacon_record import PANELS as ORIGINAL
from src.data import CACHE
from src.dividend_model import Quotes

from .feather_grade import evaluate, points
from .nearby_data import BANK, file_digest
from .reader_replay import records


@dataclass(frozen=True)
class Archive:
    quotes: Quotes
    ids: np.ndarray
    rows: np.ndarray
    ptr: np.ndarray
    slots: np.ndarray

    def coordinates(self, j, head):
        return points(self.ids, self.ptr, self.slots, head, j)

    def label(self, data, j, head):
        values = self.coordinates(j, head)
        return evaluate(data, self.rows, self.ids, values)


def inputs(panel, y, words):
    record = next(r for r in records("feather_openings") if r["panel"] == panel)
    path = CACHE / "feather" / (panel + "-unpaid.npz")
    require(
        path.stat().st_size == int(record["size"]) and file_digest(path) == record["sha"],
        "Unverified quotation capture",
    )
    with np.load(path) as a:
        ids = words.addresses
        read = Quotes(y, ids, a)
        rows = a["rows"]
        require(
            np.array_equal(a["opening"], locate(y))
            and rows.shape == (len(ids),)
            and len(rows) == len(set(rows)) == int(record["n"]),
            "Changed question order",
        )
    if panel in ORIGINAL:
        file = CACHE / f"recovery_live_{panel}_index_single" / "tokens.npz"
        key = "spans"
    else:
        file = BANK / f"{panel}_doc.npz"
        key = "slots"
    with np.load(file) as a:
        slots = a[key]
        require(np.array_equal(words.dp, a["ptr"]), "Changed positions")
    words.verify(y, slots)
    return Archive(read, ids, rows, words.dp, slots)
