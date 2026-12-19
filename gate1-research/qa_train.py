"""Logistic calibration of independently rolled out attention controls from NewsQA only."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from qa_data import CACHE, ROOT, cohorts
from qa_encode import train_words, training
from qa_flow import probability
from qa_law import Calibrated, features, scores
from qa_pilot import objects
from qa_rate import combine, write
from scipy.optimize import minimize
from scipy.special import logsumexp

from common import digest, save_json, verify

LAW = CACHE / "calibration.npz"
RECEIPT = ROOT / "qa-training.json"
TOTAL = 36


def learned():
    with np.load(verify(LAW, json.loads(RECEIPT.read_text())["sha256"]), allow_pickle=False) as dat:
        return dict(dat)


def optimize(phi, labels):
    x = phi.astype("f8")
    n, k, d = x.shape
    rows = np.arange(n)
    expected = x[rows, labels].sum(0)

    # Ridge regularization keeps the model finite under near-perfect separation.
    def cost(theta):
        z = x @ theta
        p = probability(z)
        penalty = theta @ theta
        loss = logsumexp(z, axis=1).sum() - theta @ expected + penalty
        grad = np.einsum("nk,nkd->d", p, x) - expected + 2.0 * theta
        return float(loss), grad

    result = minimize(
        cost, np.zeros(d), jac=True, method="L-BFGS-B", options=dict(maxiter=350, ftol=1.0e-11)
    )
    if not result.success:
        raise ArithmeticError(result.message)
    w = result.x.astype("f4")
    z = x @ w
    return w, dict(
        steps=int(result.nit),
        loss=float(result.fun),
        n=n,
        correct=int((z.argmax(1) == labels).sum()),
        coefficients=w.tolist(),
    )


def train():
    t0 = clock()
    m, _, p, tok = objects()
    p = combine(p)
    raw = train_words(cohorts(tok))
    y = training()
    cohort = []
    target = []
    metadata = []
    # 36 disjoint blocks of NewsQA. All start and end at attention boundaries.
    offset = 0
    for i in range(TOTAL):
        n = (768, 896, 1024)[i % 3]
        cap = (1280, 1536, 2048)[(i // 3) % 3]
        profile = ("active", "broad")[(i // 9) % 2]
        sl = slice(offset, offset + n)
        w, c = write(y[sl], p, profile=profile, cap=cap)
        f = Calibrated(w, p, m, dict(local=np.zeros(4, "f4")))
        match = f.ids == raw[sl, None]
        gt = np.where(match.any(1), match.argmax(1), -1)
        cohort.append(f)
        target.append(gt)
        metadata.append(
            dict(
                offset=offset, n=n, profile=profile, cap=cap, missing=int((gt == -1).sum()), cost=c
            )
        )
        offset += n
    gt = np.concatenate(target)
    good = gt >= 0
    out = {}
    laws = {}

    def fit(name, xx):
        theta, log = optimize(np.concatenate(xx)[good], gt[good])
        out[name] = log
        laws[name] = theta
        print(name, int(good.sum()), log["correct"], round(clock() - t0, 1), flush=True)
        return [scores(block, theta) for block in xx]

    x0 = fit("local", [features(f) for f in cohort])
    for f, z in zip(cohort, x0, strict=True):
        f.x0 = z

    def probe(x):
        return [features(f, f.response(z)) for f, z in zip(cohort, x, strict=True)]

    x1 = fit("once", probe(x0))
    x = x1
    for j in range(1, 4):
        x = fit(f"layer{j}", probe(x))
    # Evaluate a common preliminary law at typical intermediate stages for
    # each scheme. The resulting regressions are separate shared models.
    for name in ("tied", "deep", "field"):
        phi = []
        for i, f in enumerate(cohort):
            f.gain = laws["once"]
            if name == "field":
                d = (i * 17 + 2) % 36
                z = f.integrate(steps=2, horizon=(d + 0.5) * 3 / 36)
            elif name == "deep":
                z = f.direct((i * 5 + 1) % 8, 3 / 8)
            else:
                z = f.direct((i * 3 + 1) % 4, 0.75)
            phi.append(features(f, f.response(z)))
        fit(name, phi)
    np.savez(LAW, **laws)
    info = dict(
        blocks=metadata,
        roles=out,
        observations=len(gt),
        missing=int((~good).sum()),
        seconds=clock() - t0,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        sha256=digest(LAW),
        bytes=LAW.stat().st_size,
    )
    save_json(RECEIPT, info)
    print(info["sha256"], info["bytes"], info["seconds"], flush=True)


if __name__ == "__main__":
    train()
