import json

import numpy as np
from factor_lab import ROOT, clock, heads
from memory_code import History, compress, decompress
from scipy.optimize import minimize

from budget import cap_for
from common import save_json, verify
from hidden import trajectory_path
from interpreter import PEOPLE, RECIPIENTS
from machine import attributes


def targets(task, split):
    h = json.loads(open(f"results/states-{split}.json").read())[str(task)]
    return np.load(verify(trajectory_path(task, split), h["sha256"]))


def fields(y, head):
    f = attributes.infer(y, head)[0]
    f[:, 4] = np.array([PEOPLE.index(p) for p in RECIPIENTS] + [-1])[f[:, 4]]
    return f


def remove(f):
    x = f.copy()
    x[x[:, 0] >= 3, 1] = -1
    return x


def labels(x, cells):
    lookup = {tuple(c): i for i, c in enumerate(cells)}
    return np.array([lookup[tuple(c)] for c in x])


def fit_model(rows, cells):
    ids = labels(rows, cells)
    h = History()
    feat = []
    for row in rows:
        feat.append(h.features(cells))
        h.update(row)
    x = np.array(feat, dtype=float)
    n, k, d = x.shape
    acts = np.unique(cells[:, 0])
    blocks = {i: x[:, cells[:, 0] == i, :].reshape(-1, d) for i in acts}

    def loss(w):
        p = w.reshape(5, d)
        scores = np.empty((n, k))
        for t in acts:
            scores[:, cells[:, 0] == t] = (blocks[t] @ p[t]).reshape(n, -1)
        scores -= scores.max(axis=1, keepdims=True)
        a = np.exp(scores)
        mass = a.sum(axis=1)
        obj = np.log(mass).sum() - scores[np.arange(n), ids].sum()
        delta = a / mass[:, None]
        delta[np.arange(n), ids] -= 1
        grad = np.zeros_like(p)
        for t in acts:
            grad[t] = blocks[t].T @ delta[:, cells[:, 0] == t].ravel()
        return obj + 0.5 * w @ w, grad.ravel() + w

    opt = minimize(loss, np.zeros(5 * d), jac=True, method="L-BFGS-B", options=dict(maxiter=120))
    return np.rint(opt.x.reshape(5, d) * 512).astype("<i2")


def check():
    head, _ = heads()
    out = []
    for task in (2, 5, 9):
        for reduced in [True, False] if task != 9 else [False]:
            train, test = [fields(targets(task, split), head) for split in ("train", "test")]
            z = remove(train) if reduced else train
            cells = np.unique(z, axis=0)
            start = clock()
            params = fit_model(z, cells)
            elapsed = clock() - start
            for split, data in [("train", train), ("test", test)]:
                h = History()
                errors = 0
                for c in data:
                    errors += int(c[0] >= 3 and h.holders[c[3]] != c[1])
                    h.update(c)
                arr = remove(data) if reduced else data
                ids = labels(arr, cells)
                blob = compress(ids, cells, params)
                assert np.array_equal(decompress(blob, len(arr), cells, params), ids)
                cap = cap_for(task, 2)
                row = dict(
                    task=task,
                    split=split,
                    reduced=reduced,
                    hidden=int((data[:, 0] >= 3).sum()),
                    errors=errors,
                    fit_s=elapsed,
                    bytes=len(blob) + 32,
                    cap=cap,
                    excess=len(blob) + 32 - cap,
                )
                print(row, flush=True)
                out.append(row)
    save_json(ROOT / "memory-cost.json", out)


if __name__ == "__main__":
    check()
