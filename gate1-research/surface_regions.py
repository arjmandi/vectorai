"""Shared projection planes and case-sensitive entropy model, calibrated from NewsQA."""

import json
from time import perf_counter as clock

import numpy as np
from qa_wire import MAX_SIGNS, REGION_BITS, SIZE
from surface_fit import CACHE, ROOT, objects, training
from surface_public import FIRST, LAST

from common import digest, save_json, verify

PLANES = CACHE / "regions.npz"
PIN = ROOT / "surface-regions.json"
WIDTH = (LAST - FIRST + SIZE - 1) // SIZE


def membership(d, seed=11731):
    rng = np.random.default_rng(seed)
    level = [np.arange(FIRST, LAST)]
    for _ in range(REGION_BITS):
        branches = []
        for ids in level:
            a = d[ids]
            a -= a.mean(0)
            q = rng.normal(size=a.shape[1]).astype("f4")
            for _ in range(4):
                q = a.T @ (a @ q)
                q /= max(np.linalg.norm(q), 1.0e-9)
            ix = ids[np.argsort(a @ q, kind="stable")]
            branches.extend((ix[: len(ids) // 2], ix[len(ids) // 2 :]))
        level = branches
    g = np.zeros((SIZE, WIDTH), "u2")
    for i, ix in enumerate(level):
        g[i, : len(ix)] = ix
    assert np.array_equal(np.sort(g[g > 0]), np.arange(FIRST, LAST))
    return g


def fit(d, train):
    rng = np.random.default_rng(744078)
    groups = membership(d)
    valid = groups > 0
    count = np.bincount(train, minlength=len(d))
    prior = np.log(0.5 + count[groups]).astype("f4")
    # Random real linear measurements of a group's centered cosine responses.
    basis = rng.standard_normal((SIZE, WIDTH, MAX_SIGNS), dtype="f4")
    basis *= valid[:, :, None]
    basis -= valid[:, :, None] * (basis.sum(1, keepdims=True) / valid.sum(1)[:, None, None])
    expected = np.empty_like(basis)
    for start in range(0, SIZE, 16):
        ix = slice(start, start + 16)
        v = d[groups[ix]]
        expected[ix] = (v @ v.transpose(0, 2, 1)) @ basis[ix]
    sigma = np.sqrt((expected**2).sum(1, keepdims=True) / valid.sum(1)[:, None, None])
    basis /= np.maximum(sigma, 1.0e-6)
    expected /= np.maximum(sigma, 1.0e-6)
    return dict(groups=groups, valid=valid, prior=prior, basis=basis, expected=expected)


def load():
    with np.load(verify(PLANES, json.loads(PIN.read_text())["sha256"]), allow_pickle=False) as dat:
        return dict(dat)


def main():
    m, tok, p, d = objects()
    train = training(tok)
    t = clock()
    bank = fit(d, train)
    np.savez(PLANES, **bank)
    data = dict(
        size=SIZE,
        width=WIDTH,
        distribution=np.bincount(bank["valid"].sum(1)).tolist()[-2:],
        bytes=PLANES.stat().st_size,
        fit_s=clock() - t,
        sha256=digest(PLANES),
        train=len(train),
    )
    print(data, flush=True)
    save_json(PIN, data)


if __name__ == "__main__":
    main()
