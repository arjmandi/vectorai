"""Provenance and writer-side data locations. Paths are relative to gate1/."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CACHE = Path("tmp")
OUTPUT = Path("results")
ZOOM = Path("../zoom")
BOOK = Path("../bookfield/tmp")
MINILM = BOOK / "minilm"
RAYS = ZOOM / "tmp/rays"
BOOKS = (24, 27, 32, 41)
TASKS = (5, 9, 2)
BOOK_CAPS = (16384, 32768, 49152)
PERCENTS = (2, 4, 8)
MANIFEST = ZOOM / "results/rays_inputs.csv"
RAYS_HASH = "8ceb0f0e0e7ee181f49666c966fca514f301e57a57c3714e1ac7f396ef0c4540"
BABI_HASH = "84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected=None):
    if expected is None:
        verify(MANIFEST, RAYS_HASH)
        with MANIFEST.open(newline="") as f:
            rows = {r["name"]: r for r in csv.DictReader(f)}
        expected = rows[path.name]["sha256"]
    if digest(path) != expected:
        raise ValueError(f"Wrong SHA-256 for {path.name}")
    return path


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_array(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("wb") as stream:
        np.save(stream, data, allow_pickle=False)
    tmp.replace(path)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
