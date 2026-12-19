"""Training-only public projection and vocabulary readout for natural text."""

import argparse
import json

import numpy as np
from common import BOOK, CACHE, OUTPUT, digest, save_array, save_csv, save_json, verify
from scipy.linalg import eigh

TRAIN = ("wild", "glass")
HELD = ("alice", "oz")
BOOK_NAMES = TRAIN + HELD
WIDTH = 24
ASSETS = CACHE / "lexical"
UNEMBED = ASSETS / "unembed.npy"
PROJECTION = ASSETS / "projection.npz"


def inputs():
    files = [
        BOOK / "vocab.npy",
        *(
            BOOK / f"{name}-{s}"
            for name in BOOK_NAMES
            for s in ("hidden.npy", "ids.npy", "passages.json")
        ),
    ]
    for name in BOOK_NAMES:
        files.append(BOOK.parent / "data" / f"{name}.json")
    return files


def manifest():
    rows = [{"name": f.name, "bytes": f.stat().st_size, "sha256": digest(f)} for f in inputs()]
    save_csv(OUTPUT / "lexical-inputs.csv", rows)


def hidden(name):
    x = np.load(BOOK / f"{name}-hidden.npy", mmap_mode="r")
    return x.astype(np.float64)


def labels(name):
    return np.load(BOOK / f"{name}-ids.npy").astype(np.int32)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-10)


def centroids(x, y):
    idx, group, count = np.unique(y, return_inverse=True, return_counts=True)
    total = np.stack([np.bincount(group, weights=x[:, i]) for i in range(x.shape[1])], axis=1)
    return idx, group, count, total / count[:, None]


def project(x, y, kind):
    mean = x.mean(axis=0)
    z = x - mean
    total = z.T @ z
    if kind == "pca":
        w = eigh(total)[1][:, -WIDTH:]
    elif kind == "separation":
        _, group, count, center = centroids(z, y)
        between = (center * count[:, None]).T @ center
        within = total - between
        w = eigh(between, within + np.eye(len(within)) * 0.02 * np.trace(within) / len(within))[1][
            :, -WIDTH:
        ]
    elif kind == "embedding":
        target = unit(np.load(BOOK / "vocab.npy").astype(float))[y]
        cross = z.T @ target
        reg = total + np.eye(len(total)) * 0.002 * np.trace(total) / len(total)
        coef = np.linalg.solve(reg, cross)
        v = eigh(coef.T @ total @ coef)[1][:, -WIDTH:]
        w = coef @ v
    else:
        raise ValueError("Unknown basis")
    w = w * (0.5 / (z @ w).std(axis=0))
    return mean, w


def classifier(z, y):
    idx, group, count, center = centroids(z, y)
    residual = z - center[group]
    cov = residual.T @ residual / len(z)
    precision = np.linalg.inv(cov + np.eye(len(cov)) * (np.trace(cov) / len(cov)) * 0.05)
    w = precision @ center.T
    b = -0.5 * (center.T * w).sum(axis=0) + np.log(count / count.sum())
    # Public vocabulary, no test-specific tokens or position-indexed arrays.
    vocab = np.load(BOOK / "vocab.npy", mmap_mode="r").shape[0]
    reader = np.zeros((WIDTH + 1, vocab), dtype="<f4")
    reader[-1, :] = -1e8
    reader[:-1, idx] = w
    reader[-1, idx] = b
    return reader


def infer(z, reader):
    possible = np.flatnonzero(reader[-1] > -1e7)
    weights = reader[:, possible].astype(float)
    return np.concatenate(
        [
            possible[(z[i : i + 512] @ weights[:-1] + weights[-1]).argmax(axis=1)]
            for i in range(0, len(z), 512)
        ]
    )


def calibrate():
    x, y = hidden(TRAIN[0]), labels(TRAIN[0])
    xval, t = hidden(TRAIN[1]), labels(TRAIN[1])
    seen = np.isin(t, np.unique(y))
    records = []
    for kind in ("pca", "separation", "embedding"):
        center, basis = project(x, y, kind)
        reader = classifier((x - center) @ basis, y)
        pred = infer((xval - center) @ basis, reader)
        records.append(
            {
                "basis": kind,
                "train_positions": len(x),
                "valid_positions": len(xval),
                "valid_seen": int(seen.sum()),
                "valid_correct": int(np.sum(pred == t)),
                "valid_top1": float(np.mean(pred == t)),
            }
        )
    save_csv(OUTPUT / "lexical-calibration.csv", records)
    print(records, flush=True)
    return max(records, key=lambda r: r["valid_top1"])["basis"]


def state_path(name):
    return ASSETS / f"{name}.npy"


def prepare(kind):
    x = np.concatenate([hidden(name) for name in TRAIN])
    y = np.concatenate([labels(name) for name in TRAIN])
    center, basis = project(x, y, kind)
    reader = classifier((x - center) @ basis, y)
    ASSETS.mkdir(parents=True, exist_ok=True)
    save_array(UNEMBED, reader)
    np.savez(PROJECTION, center=center, basis=basis)
    report = {"selection": kind, "training_types": len(np.unique(y)), "training_positions": len(x)}
    for f in (PROJECTION, UNEMBED):
        report[f.name] = {"bytes": f.stat().st_size, "sha256": digest(f)}
    del x, y
    for name in BOOK_NAMES:
        z = (hidden(name) - center) @ basis
        save_array(state_path(name), z)
        doc = json.loads((BOOK / f"{name}-passages.json").read_text())
        nbytes = sum(len(r["text"].encode()) for r in doc)
        report[name] = {
            "positions": len(z),
            "utf8": nbytes,
            "cap": (nbytes * 8 + 99) // 100,
            "state_bytes": z.nbytes,
            "sha256": digest(state_path(name)),
        }
    save_json(OUTPUT / "lexical-shared.json", report)


def states(name):
    meta = json.loads((OUTPUT / "lexical-shared.json").read_text())[name]
    return np.load(verify(state_path(name), meta["sha256"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    manifest()
    kind = calibrate()
    if args.freeze:
        prepare(kind)
