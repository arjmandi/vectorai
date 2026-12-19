"""Training-only public binary vocabularies for the static control."""

import json

import numpy as np
from common import OUTPUT, TASKS, digest, save_json, verify
from hidden import trajectory_path

from .assets import ROOT, head
from .attributes import WIDTHS, infer
from .tree import LEVELS

SEED = 58017


def children(x, rng):
    if len(x) < 2 or np.all(x[0] == x):
        return np.ones(len(x), bool)
    z = x - x.mean(axis=0)
    axis = np.linalg.eigh(z.T @ z)[1][:, -1]
    starts = [z @ axis > 0]
    for _ in range(3):
        a, b = rng.choice(len(x), size=2, replace=False)
        starts.append(z @ (z[a] - z[b]) > 0)
    best = np.inf
    chosen = starts[0]
    for first in starts:
        for _ in range(32):
            if first.all() or not first.any():
                break
            u, v = z[first].mean(0), z[~first].mean(0)
            nxt = 2 * z @ (u - v) > u @ u - v @ v
            cost = np.sum((z[first] - u) ** 2) + np.sum((z[~first] - v) ** 2)
            if cost < best:
                chosen, best = first, cost
            if np.array_equal(nxt, first):
                break
            first = nxt
    return chosen


def train(h, ids, variant, levels=LEVELS):
    rng = np.random.default_rng(SEED)
    codebook = np.zeros((2 ** (levels + 1), h.shape[1]))
    x = h.copy()
    if variant:
        onehot = np.column_stack([np.eye(k + 1)[a + 1] for a, k in zip(ids.T, WIDTHS, strict=True)])
        x = np.column_stack((x, onehot * (np.mean(np.sum(h * h, axis=1)) / 2) ** 0.5))

    def node(row, which, d):
        select = which
        if variant:
            _, idx, count = np.unique(ids[which], axis=0, return_inverse=True, return_counts=True)
            select = which[idx == count.argmax()]
        codebook[row] = h[select].mean(axis=0)
        if d < levels:
            mask = children(x[which], rng)
            if mask.all() or not mask.any():
                for j in range(1, levels - d + 1):
                    codebook[row << j : (row + 1) << j] = codebook[row]
                return
            node(2 * row, which[mask], d + 1)
            node(2 * row + 1, which[~mask], d + 1)

    node(1, np.arange(len(h)), 0)
    return codebook.astype("<f2")


def main():
    hashes = json.loads((OUTPUT / "states-train.json").read_text())
    x = np.concatenate(
        [np.load(verify(trajectory_path(t, "train"), hashes[str(t)]["sha256"])) for t in TASKS]
    )
    ids, _ = infer(x, np.load(head()))
    ROOT.mkdir(exist_ok=True, parents=True)
    for var in (0, 1):
        book = train(x, ids, var)
        path = ROOT / f"tree-{var:02d}-reader.npz"
        np.savez(path, table=book)
        result = {
            "seed": SEED,
            "variant": var,
            "rows": len(x),
            "levels": LEVELS,
            "reader": {"bytes": path.stat().st_size, "sha256": digest(path)},
        }
        print(result, flush=True)
        save_json(OUTPUT / f"machine-fit-tree-{var:02d}.json", result)


if __name__ == "__main__":
    main()
