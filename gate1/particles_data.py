"""Training-only 64-channel coordinate frame for the full book hidden-state experiment."""

import json

import numpy as np
from common import OUTPUT, digest, save_array, save_json, verify
from lexical_data import ASSETS, TRAIN, hidden, labels
from recalibrate import discriminant
from scipy.linalg import eigh

D = 64
LIFT = ASSETS / "particle-frame.npz"
HEAD = ASSETS / "particle-head.npy"
INFO = OUTPUT / "particle-public.json"


def prepare():
    y = np.concatenate([labels(b) for b in TRAIN])
    x = np.concatenate([hidden(b) for b in TRAIN])
    origin = x.mean(axis=0)
    x -= origin
    values, basis = eigh(x.T @ x / len(x))
    basis = basis[:, -D:]
    scale = np.sqrt(values[-D:].mean()) * 2.0
    z = x @ basis / scale
    head = discriminant(z, y, 30522)
    ASSETS.mkdir(parents=True, exist_ok=True)
    np.savez(LIFT, origin=origin, basis=basis, scale=scale)
    save_array(HEAD, head)
    detail = {
        "train": list(TRAIN),
        "positions": len(y),
        "axes": D,
        "loading": float(scale),
        "train_retained_pct": float(100 * values[-D:].sum() / values.sum()),
    }
    for f in (LIFT, HEAD):
        detail[f.name] = {"bytes": f.stat().st_size, "sha256": digest(f)}
    save_json(INFO, detail)


def asset(file):
    return verify(file, json.loads(INFO.read_text())[file.name]["sha256"])


def frame():
    with np.load(asset(LIFT)) as d:
        return dict(d)


def compress(h, model):
    return (h - model["origin"]) @ model["basis"] / model["scale"]


def lift(z, model):
    return (z * model["scale"]) @ model["basis"].T + model["origin"]


def trajectory(book):
    return compress(hidden(book), frame())


def cap_for_book(book):
    return json.loads((OUTPUT / "lexical-shared.json").read_text())[book]["cap"]


if __name__ == "__main__":
    prepare()
