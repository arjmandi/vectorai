"""Only train titles provide inputs to public quantizer and neural calibration."""

import resource

import numpy as np
import torch
from context_fit import forward
from factor_lab import ROOT, clock
from natural_code import METHODS, TOTAL, pack
from tokenizers import Tokenizer

from common import MINILM, digest, save_json, verify
from lexical_data import TRAIN, hidden
from lexical_read import classify
from lexical_score import NEG
from particles_data import HEAD, asset, compress, frame
from static import kmeans

HOME = ROOT / "tmp" / "natural"


def path(profile, m):
    return HOME / f"p{profile}-{m}.npz"


def warnings(y, frm, reader):
    # Token names are a fixed part of the task. This observes the public head only.
    tok = Tokenizer.from_file(str(verify(MINILM / "tokenizer.json")))
    marks = [tok.token_to_id(s) for s in NEG]
    pred = classify(compress(y, frm), reader)
    return np.where(np.isin(pred, marks), pred, -1)


def frequencies(ids, k):
    n = np.bincount(ids, minlength=k).astype(float)
    hist = np.rint(np.cumsum(n) / n.sum() * (TOTAL - k)).astype(int)
    return np.diff(np.r_[0, hist]) + 1


def cost(y, bank, high=None, flags=None):
    dist = (bank * bank).sum(1) - 2 * y @ bank.T
    if high is not None:
        bad = high[:, None] != flags[None, :]
        dist += np.where(high[:, None] >= 0, 65.0, 17.0) * bad
    return dist.astype("f4")


def allocate(dist, freq, bits):
    rate = -np.log2(freq.astype(float) / TOTAL)
    lo, hi = 0.0, 1000.0
    # Within each frequency, retain only the lowest distortion.
    lengths = np.unique(rate)
    order = np.argsort(rate)
    edges = np.r_[0, 1 + np.flatnonzero(np.diff(rate[order]))]
    if len(lengths) < 0.75 * len(rate):
        sub = np.minimum.reduceat(dist[:, order], edges, axis=1)
    else:
        sub = dist
        lengths = rate
    for _ in range(24):
        lam = 0.5 * (lo + hi)
        selected = (sub + lam * lengths.astype("f4")).argmin(1)
        if lengths[selected].sum() <= bits:
            hi = lam
        else:
            lo = lam
    ids = (dist + hi * rate.astype("f4")).argmin(1)
    if rate[ids].sum() > bits + 1:
        raise ArithmeticError("No feasible multiplier")
    return ids, hi


def fit_centers(y, frm, head, profile):
    # K-means initialized from training rows alone. One frequent, broad bin.
    k = 128
    rng = np.random.default_rng(74683)
    idx = rng.choice(len(y), size=20000, replace=False)
    base, _, _ = kmeans(y[idx], k - 1, 718, iterations=18)
    high = warnings(y, frm, head) if profile else None
    if profile:
        for i, j in enumerate(np.unique(high[high >= 0])):
            base[i] = y[high == j].mean(0)
    bank = np.vstack((y.mean(0), base)).astype("f4")
    freq = frequencies(np.r_[np.zeros(k, int), np.arange(k)], k)
    track = []
    x = y.astype("f4")
    for _t in range(14):
        flags = warnings(bank, frm, head) if profile else None
        dist = cost(x, bank, high, flags)
        ids, lam = allocate(dist, freq, len(x) * 2.65)
        freq = frequencies(ids, k)
        order = ids.argsort()
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(ids[order]))]
        hits = ids[order[starts]]
        bank[hits] = (
            np.add.reduceat(x[order], starts, axis=0) / np.diff(np.r_[starts, len(ids)])[:, None]
        )
        track.append(
            dict(
                used=len(hits),
                lam=lam,
                rrse=float(np.linalg.norm(x - bank[ids]) / np.linalg.norm(x)),
                bits=float(-np.log2(freq[ids] / TOTAL).mean()),
            )
        )
    return bank.astype("<f2"), freq.astype("<i4"), track, high


def write_ids(y, bank, freq, profile, frm, head, cap):
    a = warnings(y, frm, head) if profile else None
    b = warnings(bank, frm, head) if profile else None
    dist = cost(y.astype("f4"), bank.astype("f4"), a, b)
    for reserve in (40, 80, 160, 320):
        ids, _ = allocate(dist, freq, (cap - 32) * 8 - reserve)
        if len(pack(ids, freq)) + 32 <= cap:
            return ids
    raise ArithmeticError("Exceeded target")


def fit(y, z, weight, method):
    torch.manual_seed(192)
    rng = torch.Generator().manual_seed(557)
    p = {}

    def param(shape, std):
        return torch.nn.Parameter(torch.randn(shape) * std)

    for i in range(4 if method == "stack" else 1):
        a = f"{i}_"
        if method != "point":
            p[a + "att"] = param((64, 16), 0.14)
        d = 128 if method == "point" else 320
        p[a + "a"] = param((d, 96), 1 / np.sqrt(d))
        p[a + "b"] = param((96,), 0.01)
        p[a + "c"] = param((96, 64), 0.008)
        p[a + "d"] = param((64,), 0)
    opt = torch.optim.AdamW(p.values(), lr=0.002)
    Y, Z, W = [torch.tensor(x, dtype=torch.float32) for x in (y, z, weight)]
    losses = []
    for step in range(1000):
        opt.param_groups[0]["lr"] = 0.00015 + 0.001 * (1 + np.cos(np.pi * step / 1000))
        ids = torch.randint(len(y) - 127, (6, 1), generator=rng) + torch.arange(128)[None]
        pred = forward(Z[ids], p, method)
        loss = ((pred - Y[ids]).square().mean(2) * W[ids]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(p.values()), 1.0)
        opt.step()
        if step % 100 == 0 or step == 999:
            losses.append(float(loss.detach()))
    params = {k: x.detach().numpy() for k, x in p.items()}
    from context_code import predict

    with torch.no_grad():
        test = forward(Z[None, :256], p, method)[0].numpy()
    np.testing.assert_allclose(
        predict(z[:256], params, method, steps=2), test, rtol=1e-5, atol=5e-6
    )
    return params, losses


def main():
    HOME.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    y = np.vstack([hidden(b) for b in TRAIN])
    frm = frame()
    head = np.load(asset(HEAD))
    target = compress(y, frm)
    for profile in (0, 1):
        tracefile = ROOT / f"natural-train-{profile}.json"
        start = clock()
        bank, freq, curve, high = fit_centers(y, frm, head, profile)
        ids = write_ids(y, bank, freq, profile, frm, head, int(len(y) * 2.65 / 8) + 32)
        z = compress(bank[ids].astype(float), frm)
        weight = np.ones(len(y)) if high is None else 1 + 2 * (high >= 0)
        trace = dict(vq=curve, seconds=clock() - start, models={})
        print(profile, "VQ", curve[-1], trace["seconds"], flush=True)
        for i, m in enumerate(METHODS):
            start = clock()
            params, losses = ({}, []) if m == "identity" else fit(target, z, weight, m)
            out = path(profile, m)
            np.savez(out, centers=bank, frequency=freq, tag=[profile, i, len(freq)], **params)
            trace["models"][m] = dict(
                losses=losses,
                seconds=clock() - start,
                bytes=out.stat().st_size,
                sha256=digest(out),
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            save_json(tracefile, trace)
            print(profile, m, round(clock() - start, 2), flush=True)


if __name__ == "__main__":
    main()
