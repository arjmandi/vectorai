"""Separate private inputs and downstream observations using auditable numerical files."""

import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from .beacon import FIELDS, observation, require, validate_paid
from .channel import NAMES
from .data import CACHE, RESULTS

HOME = CACHE / "beacon"
PANELS = ("part1", "part2", "part3")
ALL = ("pilot", *PANELS)
TRAIN = ("tune", "check")


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def target(panel, name):
    require(panel in ALL and name in ("open", "full", "marks", "index"), "Unknown capture")
    return HOME / (panel + "-" + name + ".npz")


def record(panel, name, fields):
    dest = target(panel, name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pending")
    require(
        bool(fields)
        and all(t.dtype.kind in "biuf" and np.isfinite(t).all() for t in fields.values()),
        "Non-numeric record",
    )
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **fields)
    with np.load(tmp, allow_pickle=False) as store:
        require(
            set(store) == set(fields)
            and all(np.array_equal(store[k], v) for k, v in fields.items()),
            "Capture did not round-trip",
        )
    if dest.exists():
        if digest(dest) != digest(tmp):
            raise FileExistsError("Conflicting capture for " + panel + "-" + name)
        tmp.unlink()
    else:
        os.replace(tmp, dest)
    return {name + "_bytes": dest.stat().st_size, name + "_sha": digest(dest)}


def read(panel, name, row):
    path = target(panel, name)
    require(
        row["panel"] == panel
        and digest(path) == row[name + "_sha"]
        and path.stat().st_size == int(row[name + "_bytes"]),
        "Wrong observation inventory",
    )
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def store_observations(panel, visible, raw, ids, requests):
    check = observation(visible)
    require(
        len(ids) == len(check["question"]) == len(requests)
        and len(np.unique(requests)) == len(ids),
        "Observation order",
    )
    validate_paid(check, raw)
    return {
        **record(panel, "open", {k: check[k] for k in FIELDS}),
        **record(panel, "full", dict(raw=raw)),
        **record(panel, "index", dict(ids=ids, requests=requests)),
    }


def oldpath(panel):
    require(panel in ALL, "Unknown response archive")
    return RESULTS / ("recovery_live_" + panel + ".npz")


def old_coordinates(panel, requests):
    """Project the original archives onto addresses before performing any scoring."""
    with np.load(oldpath(panel), allow_pickle=False) as data:
        props = data["proposals"]
        order = []
        for name in NAMES:
            old = data[name]
            require(
                len(old) == len(requests) and np.array_equal(old[:, 0], requests), "Archive order"
            )
            loc = old[:, 10].astype(int) - 1
            require(np.array_equal(props[np.arange(len(old)), 0, loc], old[:, 1]), "Address")
            order.append(np.column_stack((loc, old[:, 2:4])))
    return props, np.stack(order, axis=1)
