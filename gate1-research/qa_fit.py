"""Shared projection bank for the open-question experiment."""

import json
from time import perf_counter as clock

import numpy as np
from qa_data import CACHE, ROOT, checked_model, cohorts
from qa_encode import embeddings, frame, qa_model, train_words, training
from qa_head import norm
from qa_wire import MAX_SIGNS, REGION_BITS, SIZE, WIDTH, observe

from common import digest, save_json, verify

BANK = CACHE / "regions.npz"
RECEIPT = ROOT / "qa-regions.json"


def partition(vectors, seed=711347):
    rng = np.random.default_rng(seed)
    level = [np.arange(len(vectors))]
    for _ in range(REGION_BITS):
        branches = []
        for index in level:
            s = vectors[index]
            a = s - s.mean(0)
            q = rng.normal(size=s.shape[1]).astype("f4")
            for _ in range(5):
                q = a.T @ (a @ q)
                q /= max(np.linalg.norm(q), 1e-8)
            split = index[(a @ q).argsort(kind="stable")]
            branches.extend((split[: len(index) // 2], split[len(index) // 2 :]))
        level = branches
    bank = np.zeros((SIZE, WIDTH), int)
    valid = np.zeros_like(bank, bool)
    for i, chunk in enumerate(level):
        bank[i, : len(chunk)] = chunk
        valid[i, : len(chunk)] = True
    assert np.array_equal(np.sort(bank[valid]), np.arange(len(vectors)))
    return bank, valid


def fit():
    start = clock()
    tok = checked_model()
    m = qa_model()
    vec = embeddings(m)
    center = vec[999:].mean(0)
    e = norm(vec - center)
    groups, valid = partition(e[999:])
    groups += 999
    rng = np.random.default_rng(128142)
    basis = rng.standard_normal((SIZE, WIDTH, MAX_SIGNS)).astype("f4")
    basis *= valid[:, :, None]
    basis -= valid[:, :, None] * (basis.sum(1, keepdims=True) / valid.sum(1)[:, None, None])
    # Training conditional mean of normalized readout given a public lexical direction.
    x = observe(training(), dict(**frame(), center=center))
    raw = train_words(cohorts(tok))
    s = e[raw].astype(float)
    reg = 0.001 * np.mean(np.diag(s.T @ s))
    w = np.linalg.solve(s.T @ s + reg * np.eye(s.shape[1]), s.T @ x).astype("f4")
    residual = norm(e @ w)
    gain = (x * residual[raw]).sum(1).mean()
    mean = gain * residual
    vectors = e[groups]
    gram = mean[groups] @ vectors.transpose(0, 2, 1)
    response = gram @ basis
    scales = np.sqrt(
        ((response**2) * valid[:, :, None]).sum(1, keepdims=True) / valid.sum(1)[:, None, None]
    )
    basis /= np.maximum(scales, 1.0e-5)
    response = gram @ basis
    counts = np.bincount(raw, minlength=len(vec))
    prior = np.log(counts[groups] + 0.5).astype("f4")
    stat = dict(
        active=int((counts > 0).sum()),
        cells=SIZE,
        sizes=np.bincount(valid.sum(1)).tolist()[-2:],
        gain=float(gain),
    )
    data = dict(
        groups=groups.astype("u2"),
        valid=valid,
        center=center,
        directions=basis,
        expected=response,
        prior=prior,
    )
    np.savez(BANK, **data)
    report = dict(
        **stat,
        training=len(x),
        elapsed=clock() - start,
        bytes=BANK.stat().st_size,
        sha256=digest(BANK),
    )
    save_json(RECEIPT, report)
    print(report, flush=True)


def read():
    info = json.loads(RECEIPT.read_text())
    with np.load(verify(BANK, info["sha256"]), allow_pickle=False) as dat:
        return dict(dat)


def expand(public, vec):
    cells = public["groups"]
    return dict(**public, vectors=norm(vec - public["center"])[cells], inputs=vec[cells])


if __name__ == "__main__":
    fit()
