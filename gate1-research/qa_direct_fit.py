"""Shared PCA, optimized product quantization and residual codebooks on training states."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from qa_data import CACHE, ROOT
from qa_direct import BLOCKS, BOOKS, MAX_BITS, choose
from qa_encode import training

from common import digest, save_json, verify

BANK = CACHE / "direct.npz"
SPEC = ROOT / "qa-static.json"


def assets():
    with np.load(verify(BANK, json.loads(SPEC.read_text())["sha256"]), allow_pickle=False) as dat:
        return dict(dat)


def clusters(x, k, iters, rng, old=None):
    centers = x[rng.choice(len(x), k, replace=False)].copy() if old is None else old.copy()
    for _ in range(iters):
        ix = choose(x, centers)
        order = ix.argsort()
        starts = np.r_[0, np.flatnonzero(np.diff(ix[order])) + 1]
        cnt = np.diff(np.r_[starts, len(ix)])
        centers[ix[order[starts]]] = (
            np.add.reduceat(x[order], starts, axis=0, dtype="f8") / cnt[:, None]
        )
    return centers


def scalar(x, p):
    z = x @ p["basis"][:, :MAX_BITS]
    levels = np.zeros((MAX_BITS, 5, 16), np.float32)
    error = np.full((MAX_BITS, 5), np.inf)
    error[:, 0] = (z * z).mean(0)
    for j in range(MAX_BITS):
        col = np.sort(z[:, j]).astype("f8")
        prefix = np.r_[0, np.cumsum(col)]
        for b in range(1, 5):
            n = 1 << b
            v = col[((np.arange(n) + 0.5) * len(col) / n).astype(int)]
            for _ in range(12):
                cut = np.r_[0, col.searchsorted((v[1:] + v[:-1]) * 0.5), len(col)]
                v = np.diff(prefix[cut]) / np.maximum(1, np.diff(cut))
            levels[j, b, :n] = v
            error[j, b] = np.mean((col - np.repeat(v, np.diff(cut))) ** 2)
    gain = error[:, :-1] - error[:, 1:]
    cnt = np.zeros(MAX_BITS, int)
    picks = []
    for _ in range(MAX_BITS):
        choice = np.argmax(np.where(cnt == 4, -np.inf, gain[np.arange(MAX_BITS), cnt.clip(0, 3)]))
        cnt[choice] += 1
        picks.append(choice)
    p.update(axis=np.array(picks, dtype="i2"), levels=levels)


def opq(x, p, r, rng):
    # Interleave the PCA axes, then alternate codebook fits and orthogonal Procrustes.
    rot = p["basis"][:, np.concatenate([np.arange(j, x.shape[1], r) for j in range(r)])]
    old = [None] * r
    history = []
    for i in range(8):
        rows = np.array_split(x @ rot, r, axis=1)
        reconstructed = []
        for j, part in enumerate(rows):
            old[j] = clusters(part, 16, 10 if i == 0 else 3, rng, old[j])
            reconstructed.append(old[j][choose(part, old[j])])
        y = np.column_stack(reconstructed)
        left, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
        rot = left @ vt
        history.append(float(np.mean((x - y @ rot.T) ** 2)))
    p[f"rot{r}"] = rot
    for j, block in enumerate(old):
        p[f"c{r}_{j}"] = block
    return history


def train():
    t0 = clock()
    rng = np.random.default_rng(763208)
    y = training()
    p = dict(mu=y.mean(0, dtype="f8").astype("f4"))
    x = y - p["mu"]
    p["basis"] = np.linalg.eigh(x.T @ x)[1][:, ::-1].copy()
    scalar(x, p)
    meta = dict(pca_s=clock() - t0, total=len(y))
    print("scalar", round(clock() - t0, 1), flush=True)
    t = clock()
    feats = x[rng.choice(len(x), 12288, replace=False)]
    trace = {}
    for n in BLOCKS:
        trace[n] = opq(feats, p, n, rng)
        print("opq", 4 * n, round(trace[n][-1], 6), round(clock() - t, 1), flush=True)
    meta.update(opq_s=clock() - t, opq_train=len(feats), opq=trace)
    t = clock()
    feats = x[rng.choice(len(x), 24576, replace=False)]
    banks = []
    ll = []
    for j in range(BOOKS):
        c = clusters(feats, 256, 15, rng)
        banks.append(c)
        feats -= c[choose(feats, c)]
        ll.append(float((feats * feats).mean()))
        print("rvq", (j + 1) * 8, round(ll[-1], 6), round(clock() - t, 1), flush=True)
    p["books"] = np.stack(banks)
    np.savez(BANK, **p)
    meta.update(
        rvq_s=clock() - t,
        rvq_train=len(feats),
        rvq=ll,
        elapsed=clock() - t0,
        bytes=BANK.stat().st_size,
        sha256=digest(BANK),
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_json(SPEC, meta)


if __name__ == "__main__":
    train()
