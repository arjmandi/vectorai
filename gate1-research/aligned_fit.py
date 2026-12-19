"""Continuous metric on hidden states. Learn an entropy-constrained vector quantizer."""

import resource

import numpy as np
import torch
from factor_lab import ROOT, clock
from natural_code import METHODS, TOTAL, pack
from natural_fit import allocate, cost, fit, frequencies
from prose_data import tokenizer

from common import digest, save_json
from lexical_data import TRAIN, hidden, labels
from lexical_read import classify
from lexical_score import NEG
from particles_data import HEAD, asset, compress, frame
from recalibrate import discriminant
from static import kmeans

HOME = ROOT / "tmp" / "aligned"
TRACE = ROOT / "aligned-train.json"
TASKS = (*NEG, "now", "then", "before", "after", "already", "still")
HEADFILE = HOME / "directions.npz"


def path(m):
    return HOME / (m + ".npz")


def make_axis(y):
    # The only supervision in this metric is earlier, public, training wordpieces.
    tok = tokenizer()
    labels_all = np.concatenate([labels(b) for b in TRAIN])
    w = discriminant(y, labels_all, 30522)
    valid = np.flatnonzero(w[-1] > -1e7)
    sub = np.array([tok.token_to_id(t) for t in TASKS])
    assert np.isin(sub, valid).all()
    np.savez(HEADFILE, active=valid, weights=w[:, valid], focus=np.searchsorted(valid, sub))
    return labels_all


def feature(y, axis):
    # Soft ratios to the strongest logit, never output a word identity.
    w = axis["weights"]
    values = []
    for j in range(0, len(y), 512):
        scores = y[j : j + 512].astype("f4") @ w[:-1] + w[-1]
        q = scores[:, axis["focus"]] - scores.max(axis=1, keepdims=True)
        values.append(np.exp(q * 0.5))
    return np.vstack(values)


def coords(y, a):
    return np.column_stack((y.astype("f4"), 8 * a))


def fit_bank(y, a, axis):
    k = 128
    y0 = y.astype("f4")
    x = coords(y, a)
    seed = 74683
    idx = np.random.default_rng(seed).choice(len(y), size=20000, replace=False)
    base, _, _ = kmeans(y[idx], k - 1, 718, iterations=18)
    salience = a**2
    base[: a.shape[1]] = salience.T @ y / salience.sum(0)[:, None].clip(min=1e-10)
    bank = np.vstack((y.mean(0), base)).astype("f4")
    freq = frequencies(np.r_[np.zeros(k, int), np.arange(k)], k)
    track = []
    for _ in range(14):
        dist = cost(x, coords(bank, feature(bank, axis)))
        ids, lam = allocate(dist, freq, len(x) * 2.65)
        freq = frequencies(ids, k)
        order = ids.argsort()
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(ids[order]))]
        hits = ids[order[starts]]
        bank[hits] = (
            np.add.reduceat(y0[order], starts, axis=0) / np.diff(np.r_[starts, len(ids)])[:, None]
        )
        track.append(
            dict(
                used=len(hits),
                lam=lam,
                rrse=float(np.linalg.norm(y0 - bank[ids]) / np.linalg.norm(y0)),
                bits=float(-np.log2(freq[ids] / TOTAL).mean()),
            )
        )
    return bank.astype("<f2"), freq.astype("<i4"), track


def allocate_record(dist, freq, cap):
    for reserve in (40, 80, 160, 320):
        ids, lam = allocate(dist, freq, (cap - 32) * 8 - reserve)
        if len(pack(ids, freq)) + 32 <= cap:
            return ids, lam
    raise ArithmeticError("too long")


def train():
    HOME.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    y = np.vstack([hidden(b) for b in TRAIN])
    frm = frame()
    head = np.load(asset(HEAD))
    target = compress(y, frm)
    start = clock()
    truth = make_axis(y)
    with np.load(HEADFILE) as f:
        axis = dict(f)
    a = feature(y, axis)
    bank, freq, curve = fit_bank(y, a, axis)
    dist = cost(coords(y, a), coords(bank, feature(bank, axis)))
    ids, _ = allocate_record(dist, freq, int(len(y) * 2.65 / 8) + 32)
    z = compress(bank[ids].astype(float), frm)
    weight = 1 + 2 * a.max(1)
    tok = tokenizer()
    keys = [tok.token_to_id(word) for word in (*TASKS, "he", "she")]
    trace = dict(
        time=clock() - start,
        curve=curve,
        positions=len(y),
        models={},
        public_writer=dict(bytes=HEADFILE.stat().st_size, sha256=digest(HEADFILE)),
        vocabulary=len(axis["active"]),
    )
    # The metric is a shared writer asset. Centroids may represent many distinct words.
    cells = []
    for c in np.unique(ids):
        _, hist = np.unique(truth[ids == c], return_counts=True)
        cells.append(dict(positions=int(hist.sum()), types=len(hist), mode=int(hist.max())))
    trace["occupancy"] = cells
    for i, m in enumerate(METHODS):
        t = clock()
        params, losses = ({}, []) if m == "identity" else fit(target, z, weight, m)
        out = path(m)
        np.savez(out, centers=bank, frequency=freq, tag=[2, i, len(freq)], **params)
        from context_code import predict

        p = classify(predict(z, params, m), head)
        check = {
            tok.id_to_token(k): [
                int((truth == k).sum()),
                int(((truth == k) & (p == k)).sum()),
                int(((truth != k) & (p == k)).sum()),
            ]
            for k in keys
        }
        trace["models"][m] = dict(
            losses=losses,
            seconds=clock() - t,
            bytes=out.stat().st_size,
            sha256=digest(out),
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            calibration=check,
        )
        save_json(TRACE, trace)
        print(m, round(clock() - t, 2), check["not"], check["now"], flush=True)


if __name__ == "__main__":
    train()
