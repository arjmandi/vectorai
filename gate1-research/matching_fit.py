"""Headwise attention matching from Wild calibration only. No test queries here."""

import hashlib
import io
import json
import resource

import numpy as np
from factor_lab import ROOT, clock
from matching_code import CAP, SLOTS, decode, encode, quant, weights

from common import BOOKS, digest, save_json
from novels import calibration, original

HOME = ROOT / "tmp" / "matching"
TRACE = ROOT / "matching"
KINDS = ("rms", "omp")


def target(q, k, v, nref=512):
    # Match the FP64 block size, scaling, and operations in novels.attend.
    out = np.empty((len(q), 32), float)
    features = np.empty((nref, len(k)), dtype="f4")
    ssq = np.zeros(len(k))
    mass = np.zeros(len(q))
    shift = np.zeros(len(q))
    for j in range(0, len(q), 64):
        group = slice(j, j + 64)
        x = q[group] @ k.T
        x /= np.sqrt(32)
        shift[group] = x.max(1)
        x -= shift[group, None]
        np.exp(x, out=x)
        if j < nref:
            features[j : j + 64] = x
        mass[group] = x.sum(1)
        out[group] = (x @ v) / mass[group, None]
        x /= mass[group, None]
        ssq += np.einsum("ij,ij->j", x, x)
        del x
    return out, features, ssq, mass, shift


def nnls(x, y, iters=0):
    # Algorithm 3 with exact spectral norm for the step size.
    w = np.linalg.lstsq(x, y, rcond=None)[0]
    lo, hi = np.exp((-3.0, 3.0)) if iters else (0.0, np.exp(7.0))
    w = np.clip(w, lo, hi)
    if iters:
        lipschitz = np.linalg.norm(x, 2) ** 2
        for _ in range(iters):
            w = np.clip(w - x.T @ (x @ w - y) / lipschitz, lo, hi)
    return w


def omp(features, mass, slots):
    residual = mass.copy()
    used = []
    keep = []
    results = {}
    # Save the first complete prefix for each precision. Refit after pruning.
    while len(keep) < max(slots):
        score = residual.astype("f4") @ features
        score[used] = -np.inf
        pick = int(np.argmax(score))
        if not np.isfinite(score[pick]) or len(used) >= min(len(score), max(slots) * 32):
            raise ArithmeticError(f"Could only retain {len(keep)} compact keys")
        used.append(pick)
        keep.append(pick)
        a = features[:, keep].astype(float)
        w = nnls(a, mass)
        while np.any(w < np.exp(-7)):
            mask = w >= np.exp(-7)
            keep = [key for key, retain in zip(keep, mask, strict=True) if retain]
            a = a[:, mask]
            w = nnls(a, mass)
        residual = mass - a @ w
        if len(keep) in slots and len(keep) not in results:
            results[len(keep)] = (np.array(keep), np.log(w), len(used))
    return results


def values(q, k, b, y, bits):
    k = quant(k, bits)[1]
    b = b.astype("<f2").astype(float)
    design = weights(q, k, b)
    v = np.linalg.lstsq(design, y, rcond=None)[0]
    rounded = quant(v, bits)[1]
    scale = np.linalg.norm(y)
    return v, dict(
        condition=float(np.linalg.cond(design)),
        continuous=float(np.linalg.norm(design @ v - y) / scale),
        stored=float(np.linalg.norm(design @ rounded - y) / scale),
        max_value=float(np.max(np.abs(v))),
    )


def fit(book):
    source_k, source_v = original(book)
    x = calibration("train")
    y = np.empty_like(x)
    data = {f"{kind}{bits}": [] for kind in KINDS for bits in SLOTS}
    logs = []
    start = clock()
    for h in range(12):
        t = clock()
        k, v, q = [np.ascontiguousarray(a[:, h], dtype=float) for a in (source_k, source_v, x)]
        y[:, h], feat, ssq, mass, shift = target(q, k, v)
        setup = clock() - t
        t = clock()
        rank = np.argsort(-ssq)
        sort = clock() - t
        t = clock()
        search = omp(feat, mass[: len(feat)] * (min(SLOTS.values()) / len(k)), set(SLOTS.values()))
        pursuit = clock() - t
        del feat
        for kind in KINDS:
            for bits, n in SLOTS.items():
                key = f"{kind}{bits}"
                t = clock()
                if kind == "rms":
                    ids = rank[:n]
                    w = nnls(np.exp(q @ k[ids].T / np.sqrt(32) - shift[:, None]), mass, 2)
                    b = np.log(w)
                    tried = n
                else:
                    ids, b, tried = search[n]
                c = k[ids]
                f, info = values(q, c, b, y[:, h], bits)
                data[key].append((c, b, f))
                logs.append(
                    dict(
                        method=key,
                        head=h,
                        slots=n,
                        tried=tried,
                        compute_reference_s=setup,
                        search_s=sort if kind == "rms" else pursuit,
                        fit_s=clock() - t,
                        **info,
                    )
                )
        print(book, h + 1, round(clock() - start, 1), [x["tried"] for x in logs[-2:]], flush=True)
    stream = io.BytesIO()
    np.save(stream, y)
    sha = hashlib.sha256(stream.getbuffer()).hexdigest()
    old = json.loads(open(f"results/teacher-{book}-train.json").read())
    assert old["sha256"] == sha
    assets = {}
    for kind in KINDS:
        for bits, n in SLOTS.items():
            method = f"{kind}{bits}"
            a, b, c = [np.stack(cols) for cols in zip(*data[method], strict=True)]
            wire = encode(a, b, c, bits, kind)
            k, beta, v = decode(wire)
            np.testing.assert_array_equal(k, quant(a, bits)[1])
            np.testing.assert_array_equal(v, quant(c, bits)[1])
            np.testing.assert_array_equal(beta, b.astype("<f2").astype(float))
            dest = HOME / f"{book}-{method}.bin"
            dest.write_bytes(wire)
            assets[method] = dict(
                sha256=digest(dest),
                header=32,
                cap=len(wire),
                kv=n * 12 * (128 if bits == 16 else 64),
                scales=n * 12 * (0 if bits == 16 else 4),
                bias=n * 12 * 2,
                padding=CAP - 32 - n * 12 * (130 if bits == 16 else 70),
            )
    save_json(
        TRACE / f"{book}.json",
        dict(
            assets=assets,
            training_hash=sha,
            log=logs,
            seconds=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


def main():
    HOME.mkdir(exist_ok=True, parents=True)
    TRACE.mkdir(exist_ok=True, parents=True)
    for book in BOOKS:
        if not (TRACE / f"{book}.json").exists():
            fit(book)


if __name__ == "__main__":
    main()
