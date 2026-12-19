"""Calibrate conditional vector quantization on the original three training sets."""

import json

import numpy as np
from factor_lab import ROOT, clock, heads
from scene_codec import analyze, encode, indices, prototypes

from common import digest, save_json, verify
from hidden import trajectory_path
from innovation_data import items
from innovation_run import path
from machine import attributes, observations, words
from phase_score import observe
from static import kmeans

PRIOR = ROOT / "tmp" / "scene.npz"


def training():
    hashes = json.loads(open("results/states-train.json").read())
    return np.unique(
        np.vstack(
            [
                np.load(verify(trajectory_path(t, "train"), hashes[str(t)]["sha256"]))
                for t in (2, 5, 9)
            ]
        ),
        axis=0,
    )


def fit(head, word):
    y = training()
    # Restrict calibration to the pilot grammar using the public training head.
    allfields = attributes.infer(y, head)[0]
    lines = words.decode(words.predict(y, word), word)
    loc = np.array([" is in " in s or " is not in " in s for s in lines])
    keep = (allfields[:, 0] != 3) & ((allfields[:, 0] != 1) | loc)
    y, fields, loc = y[keep], allfields[keep], loc[keep]
    unique, idx = np.unique(fields, axis=0, return_inverse=True)
    lookup = np.full(6 * 8 * 7 * 4 * 5, -1, "<i2")
    lookup[np.ravel_multi_index((unique + 1).T, (6, 8, 7, 4, 5))] = np.arange(len(unique))
    # Stationary place and movement share a semantic label but differ in context.
    mean = np.zeros((len(unique), 24))
    stationary = np.zeros_like(mean)
    for j in range(len(unique)):
        mask = idx == j
        mean[j] = y[mask & ~loc].mean(0) if np.any(mask & ~loc) else y[mask].mean(0)
        stationary[j] = y[mask & loc].mean(0) if np.any(mask & loc) else mean[j]
    residual = np.zeros((5, 5, 24))
    for typ, k in [(0, 5), (2, 4), (4, 3)]:
        mask = (fields[:, 0] == typ) & ~loc
        x = y[mask] - mean[idx[mask]]
        candidates = [kmeans(x, k, seed) for seed in range(24)]
        residual[typ, :k] = min(candidates, key=lambda v: np.sum((x - v[0][v[2]]) ** 2))[0]
    return dict(
        means=mean.astype("<f2"),
        stationary=stationary.astype("<f2"),
        lookup=lookup,
        residual=residual.astype("<f2"),
    )


def extract(y, head, model):
    fields = attributes.infer(y, head)[0]
    digits, positions = zip(*(analyze(a) for a in fields.reshape(-1, 9, 5)), strict=True)
    pos = np.array(positions) + 9 * np.arange(len(digits))[:, None]
    ids = indices(fields, model)
    residual = y - model["means"][ids]
    styles = []
    for j, k in enumerate((3, 5, 5, 4, 4, 5, 5)):
        i = pos[:, j]
        delta = residual[i, None] - prototypes(model, ids[i], fields[i, 0])[:, :k]
        styles.append((delta**2).sum(2).argmin(1))
    return np.array(digits), np.stack(styles, axis=1)


def main():
    from factor_lab import isolated

    head, word = heads()
    start = clock()
    model = fit(head, word)
    PRIOR.parent.mkdir(parents=True, exist_ok=True)
    np.savez(PRIOR, **model)
    info = dict(bytes=PRIOR.stat().st_size, seconds=clock() - start, sha256=digest(PRIOR))
    print(info)
    results = {}
    with isolated("scene_codec", PRIOR) as c:
        for d in items(16):
            if d.order not in ["structured", "reordered", "edit42", "independent", "reworded"]:
                continue
            y = np.load(path(d.key))
            wire, meta = encode(*extract(y, head, model), 2048)
            result = c.request(wire)
            stats, pred = observe(result, observations.prepare(d, word))
            record = dict(
                **meta, **stats, rrse=float(np.linalg.norm(y - result["z"]) / np.linalg.norm(y))
            )
            print(d.order, record)
            results[d.key] = record
    save_json(ROOT / "scene-pilot.json", dict(model=info, scores=results))


if __name__ == "__main__":
    main()
