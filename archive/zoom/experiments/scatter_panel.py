"""Verify the role panel, the first 96 observations and the remaining 416."""

import csv

import numpy as np

from src.data import ROOT
from src.role_features import HOME
from src.role_grade import PRIMARY
from src.vertex_data import titles
from src.vertex_study import verify

from .influence_read import obtain
from .role_panel import get
from .scatter_read import identity


def table(name):
    with (ROOT / "results" / ("scatter_" + name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def panels(split):
    if split not in ("val", "test"):
        raise ValueError("Check split")
    for item in ("SCATTER", "SCATTER-READ", "SCATTER-" + split.upper(), "SCATTER-FIT"):
        verify(item + ".sha256")
    data = get(split)
    obs = obtain(split, data)
    ledger = table(split + "_read")
    if tuple(int(x["book"]) for x in ledger) != titles(split):
        raise ValueError("Check ledgers")
    for b in titles(split):
        mask = data["title"] == b
        out = {
            k: v[mask]
            for k, v in data.items()
            if k in ("title", "ids", "words", "role_faces", PRIMARY)
        }
        f = identity(split, b, ledger)
        with np.load(f, allow_pickle=False) as t:
            z = t["z"]
            price = t["price"]
        if (
            z.shape != out["ids"].shape
            or z.shape != price.shape
            or price.dtype.kind not in "ui"
            or (price < 3).any()
            or (price > 384).any()
            or not np.isfinite(z).all()
        ):
            raise ValueError("Missing or invalid inputs")
        c = obs["k"][mask]
        np.testing.assert_array_equal(np.take_along_axis(z, c, axis=1), obs["z"][mask])
        np.testing.assert_array_equal(np.take_along_axis(price, c, axis=1), obs["price"][mask])
        yield b, out, z, price


def file(b):
    if b not in titles("test"):
        raise ValueError("Check sealed test group")
    return HOME / f"scatter-decision-{b}.npz"
