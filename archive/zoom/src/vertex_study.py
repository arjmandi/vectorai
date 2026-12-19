"""Frozen families, numerical selection, and identities for the novel comparison."""

import csv
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256

import numpy as np

from .edge_data import digest
from .vertex_atlas import BANK, DIRECTIONS, Atlas
from .vertex_centroids import BOOK, Quantizer
from .vertex_data import FOLDER, RESULTS, ROOT, D, N

BUDGET = 256
MENU = ("word", "offset")
DETAILS = (2, 4, 6, 12, 24)
GRID = {"gradient": (0.5, 1.5, 5.0), "ordinary": (0.05, 0.2, 1.0), "shrink_anchor": (0.2, 1.5)}
DATA = FOLDER / "packets"
CHECKS = ("reference", "half", "bm", "dense", "mixed", "trained")
SHAPES = {
    "word": (3, 0),
    "offset": (3, 1),
    "vq": (3, 0),
    "scalar": (3, 0),
    "residual": (28, 0),
    **{f"rate{k}": (k, "extra" if k > 3 else 0) for k in DETAILS},
}


@dataclass(frozen=True)
class Recipe:
    key: str
    group: str
    fit: str
    ridge: float | None
    probes: int = BUDGET
    family: str = ""


def validation():
    recipes = []
    for group in MENU:
        for method, options in GRID.items():
            for i, ridge in enumerate(options):
                key = f"{group}_{method}_{i}"
                recipes.append(Recipe(key, group, method, ridge, family=method))
        for i, ridge in enumerate(GRID["ordinary"]):
            recipes.append(
                Recipe(f"{group}_twice_{i}", group, "ordinary", ridge, 2 * BUDGET, "twice")
            )
        recipes.extend(
            [
                Recipe(group + "_active", group, "gradient", None),
                Recipe(group + "_raw", group, "original_anchor", None, 0),
                Recipe(group + "_mean", group, "mean_only", None),
            ]
        )
    return recipes + common()


def common():
    recipes = [
        Recipe("single", "scalar", "ordinary", 0.2),
        Recipe("vq", "vq", "gradient", 1.5),
        Recipe("vq_direct", "vq", "ordinary", 0.2),
        Recipe("vq_raw", "vq", "original_anchor", None, 0),
        Recipe("residual", "residual", "raw", None, 0),
    ]
    for k in DETAILS:
        name = f"rate{k}"
        recipes.append(Recipe(name, name, "gradient", 1.5))
        recipes.append(Recipe(name + "_direct", name, "ordinary", 0.2))
    return recipes


def choose(dev):
    recipes = validation()
    if set(dev) != {v.key for v in recipes}:
        raise ValueError("Incomplete development evaluation")
    for v in dev.values():
        if not (v["error"] >= 0 and 0 <= v["overlap"] <= 1 and np.isfinite(v["error"])):
            raise ValueError("Check numerical selection")

    def score(v):
        row = dev[v.key]
        return -row["overlap"] + 0.25 * row["error"], v.key

    def best(family, group=None):
        return min(
            (v for v in recipes if v.family == family and (group is None or group == v.group)),
            key=score,
        )

    winner = best("gradient")
    g = winner.group
    return [
        replace(winner, key="field"),
        replace(best("ordinary"), key="direct"),
        replace(best("twice"), key="twice"),
        replace(best("shrink_anchor"), key="anchor_fit"),
        replace(best("ordinary", g), key="same_direct"),
        replace(best("twice", g), key="same_twice"),
        Recipe("active_only", g, "gradient", None),
        Recipe("raw", g, "original_anchor", None, 0),
        Recipe("mean_only", g, "mean_only", None),
        Recipe("word", "word", "gradient", 1.5),
        Recipe("offset", "offset", "gradient", 1.5),
    ] + common()


def read_csv(key):
    with (RESULTS / f"vertices_{key}.csv").open() as f:
        return list(csv.DictReader(f))


def verify(manifest, required=()):
    lines = (ROOT / manifest).read_text().splitlines()
    verified = set()
    for line in lines:
        h, path = line.split("  ", 1)
        if path in verified or digest(ROOT / path) != h:
            raise ValueError(f"Changed sealed file {path}")
        verified.add(path)
    if not verified or not set(required).issubset(verified):
        raise ValueError("Incomplete freeze")
    return verified


def agreed(split):
    if split == "val":
        return validation()
    if split != "test":
        raise ValueError("Check split")
    verify(
        "VERTICES-CHOICES.sha256",
        ("results/vertices_choices.csv", "results/vertices_val_scores.csv"),
    )
    scores = {
        r["key"]: {t: float(r[t]) for t in ("error", "overlap")} for r in read_csv("val_scores")
    }
    picked = choose(scores)
    saved = read_csv("choices")
    if len(picked) != len(saved):
        raise ValueError("Number of choices changed")
    for expected, row in zip(picked, saved, strict=True):
        if {k: "" if v is None else str(v) for k, v in asdict(expected).items()} != row:
            raise ValueError("Choices differ from numerical rule")
    return picked


def shared():
    a = read_csv("atlas")[0]
    c = read_csv("centroids")[0]
    if digest(BANK) != a["sha256"] or digest(BOOK) != c["sha256"]:
        raise ValueError("Wrong pretrained dictionary")
    atlas = Atlas.read(BANK.read_bytes())
    tree = Quantizer.read(BOOK.read_bytes())
    bound = tree.bind(atlas)
    return atlas, bound, tree


def probes():
    if digest(DIRECTIONS) != read_csv("atlas")[0]["directions"]:
        raise ValueError("Calibration bank changed")
    q = np.load(DIRECTIONS, allow_pickle=False)
    if q.shape != (1643, N, D) or q.dtype != np.float32:
        raise ValueError("Bad calibration shape")
    return q[: 2 * BUDGET]


def identity(recipes):
    return sha256(json.dumps([asdict(r) for r in recipes], sort_keys=True).encode()).hexdigest()


def folder(b):
    return DATA / f"book-{b}"


def pack(b, sha):
    if len(sha) != 64 or sha != bytes.fromhex(sha).hex():
        raise ValueError("Bad record identifier")
    return folder(b) / (sha + ".bin")


def save(b, record):
    sha = sha256(record).hexdigest()
    f = pack(b, sha)
    if not f.exists():
        temp = f.with_suffix(".stage")
        temp.write_bytes(record)
        temp.replace(f)
    if digest(f) != sha:
        raise ValueError("Bad packet on disk")
    return sha


def read_book(b, recipes):
    root = folder(b)
    doc = json.loads((root / "sealed.json").read_bytes())
    if doc["book"] != b or doc["contract"] != identity(recipes):
        raise ValueError("Different plan")
    if [v["key"] for v in doc["records"]] != [v.key for v in recipes]:
        raise ValueError("Missing or repeated record")
    for row in doc["records"]:
        key = row["sha256"]
        p = pack(b, key)
        if (
            p.stat().st_size != row["bytes"]
            or digest(p) != key
            or (row["group"] != "residual" and row["bytes"] > row["budget"] * doc["positions"])
        ):
            raise ValueError("Wrong record or budget")
    return doc
