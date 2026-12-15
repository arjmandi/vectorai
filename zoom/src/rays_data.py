"""Test-independent access to complete source projections and calibration directions."""

import csv
from dataclasses import dataclass

import numpy as np

from .data import CACHE, RESULTS
from .tangent import Memory
from .tangent_data import HEADS, WIDTH, head, projection

FOLDER = CACHE / "rays"
VOLUMES = (24, 27, 32, 41)
NAMES = {
    24: "Sense and Sensibility",
    27: "The Adventures of Sherlock Holmes",
    32: "This Side of Paradise",
    41: "Anne of Green Gables",
}
PROBES = (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)


def verify_roster():
    with (RESULTS / "volume_inventory.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    ranked = sorted(rows, key=lambda r: (int(r["words"]), int(r["book"])))
    if len(ranked) != 20 or tuple(sorted(int(r["book"]) for r in ranked[:4])) != VOLUMES:
        raise ArithmeticError("Source roster changed")
    return {int(r["book"]): r for r in ranked[:4]}


def source(i):
    if i not in VOLUMES:
        raise ValueError("Check original book")
    return CACHE / "hop" / "volumes" / f"source-{i}.json"


def archive(i, key):
    if i not in VOLUMES or key not in ("k", "v", "queries", "means"):
        raise ValueError("Unexpected projection")
    ext = "npy" if key in ("k", "v") else "npz"
    return FOLDER / f"{i}-{key}.{ext}"


def original(i, h):
    def take(which):
        x = np.load(archive(i, which), mmap_mode="r")
        if x.ndim != 2 or x.shape[1] != HEADS * WIDTH or x.dtype != np.float16:
            raise ValueError("Wrong block geometry")
        return head(x, h)

    k = take("k")
    return Memory(k, np.zeros(len(k), "f"), take("v"))


def calibrate(h, train, n):
    b, seed = ("wild", 55543) if train else ("glass", 55544)
    if n < 1:
        raise ValueError("Empty calibration")
    x = projection(b, "q")
    return head(x[np.random.default_rng(seed).permutation(len(x))[:n]], h)


@dataclass(frozen=True)
class Roster:
    q: np.ndarray
    hidden: np.ndarray
    ptr: np.ndarray
    owner: np.ndarray


def queries():
    ptr = [0]
    q, hidden, owner = [], [], []
    for i in VOLUMES:
        with np.load(archive(i, "queries")) as f:
            if len(f["q"]) != f["ptr"][-1] or len(f["hidden"]) + 1 != len(f["ptr"]):
                raise ValueError("Wrong query layout")
            q.append(f["q"])
            hidden.append(f["hidden"])
            ptr.extend((f["ptr"][1:] + ptr[-1]).tolist())
            owner.extend([i] * len(f["hidden"]))
    if len(owner) != 406 or np.min(np.diff(ptr)) <= 0:
        raise ValueError("Incomplete panel")
    return Roster(
        np.concatenate(q).astype("f"), np.concatenate(hidden), np.asarray(ptr), np.asarray(owner)
    )
