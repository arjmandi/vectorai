"""Static alternating KV control under a strict binary storage cap.

Adaptation of the alternating update idea of KVSculpt (arXiv:2603.27819).
This study uses virtual full-book attention and no retained context or RoPE.
"""

import argparse
import json
from time import perf_counter

import numpy as np
from attention import kv_spec, kv_wire
from budget import novel
from common import BOOKS, CACHE, OUTPUT, digest, save_array, save_json, verify
from fit import complete, log_path, publish, record_path
from moments import CAP
from novels import original
from record import Payload, quantize, restore
from scipy.optimize import minimize
from static import rrse

ALTERNATE = ("alternate", "alternate_mass")
RIDGE = 1e-3
ROUNDS = 20
INNER = 50


def log_normalizer(query, k):
    logz = np.empty(len(query))
    keys = k.astype(np.float64)
    for s in range(0, len(query), 64):
        block = slice(s, s + 64)
        x = (query[block] / np.sqrt(query.shape[1])) @ keys.T
        peak = x.max(axis=1)
        x -= peak[:, None]
        np.exp(x, out=x)
        logz[block] = peak + np.log(x.sum(axis=1))
    return logz


def mass(book, panel):
    path = CACHE / f"mass-{book}.npy"
    meta = OUTPUT / f"mass-{book}.json"
    if not path.exists() or not meta.exists():
        k, _ = original(book)
        start = perf_counter()
        z = np.stack([log_normalizer(panel.x[:, j], k[:, j]) for j in range(panel.groups)])
        save_array(path, z)
        save_json(
            meta,
            {
                "book": book,
                "sha256": digest(path),
                "seconds": perf_counter() - start,
                "shape": list(z.shape),
            },
        )
    return np.load(verify(path, json.loads(meta.read_text())["sha256"]))


def weight(x, keys):
    a = x @ keys.T
    peak = a.max(axis=1)
    a -= peak[:, None]
    np.exp(a, out=a)
    denom = a.sum(axis=1)
    a /= denom[:, None]
    return a, peak + np.log(denom)


def values(a, y):
    return np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * RIDGE, a.T @ y)


def objective(flat, x, y, v, z):
    keys = flat.reshape(-1, x.shape[1])
    a, normalizer = weight(x, keys)
    residual = a @ v - y
    intermediate = residual @ v.T
    cost = np.sum(residual * residual)
    intermediate -= np.sum(a * intermediate, axis=1, keepdims=True)
    if z is not None:
        delta = normalizer - z
        cost += np.sum(delta * delta)
        intermediate += delta[:, None]
    gradient = (a * intermediate).T @ x
    return float(0.5 * cost / len(x)), (gradient / len(x)).ravel()


def rounded(keys):
    return np.column_stack([quantize(keys[:, :-1], 8)[1], keys[:, -1].astype("<f2").astype(float)])


def one_head(x, y, xv, yv, initial, z):
    def augmented(x):
        return np.column_stack([x / np.sqrt(x.shape[-1]), np.ones(len(x))])

    x, xv = augmented(x), augmented(xv)
    key = initial.copy()
    if z is not None:
        key[:, -1] += np.mean(z - weight(x, key)[1])
    best, log = (np.inf, None, None), []
    for i in range(ROUNDS + 1):
        wire = rounded(key)
        bank = values(weight(x, wire)[0], y)
        stored = quantize(bank, 8)[1]
        loss = float(np.sum((weight(xv, wire)[0] @ stored - yv) ** 2))
        if loss < best[0]:
            best = loss, wire, stored
        entry = {"round": i, "validation_sse": loss}
        log.append(entry)
        if i == ROUNDS:
            break
        v = values(weight(x, key)[0], y)
        result = minimize(
            objective,
            key.ravel(),
            args=(x, y, v, z),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": INNER, "ftol": 1e-12, "gtol": 1e-9, "maxcor": 10},
        )
        if not np.isfinite(result.fun) or result.status not in (0, 1):
            raise ArithmeticError(result.message)
        key = result.x.reshape(initial.shape)
        entry.update(
            {
                "status": int(result.status),
                "iterations": int(result.nit),
                "function_calls": int(result.nfev),
                "objective": float(result.fun),
            }
        )
    return best, log


def start_keys(panel, spec):
    path = record_path(panel.name, CAP, "kv")
    fingerprint = json.loads(log_path(panel.name, CAP, "kv").read_text())["sha256"]
    r = Payload(verify(path, fingerprint).read_bytes())
    if r.spec == spec:
        k = r.weights(spec.groups, spec.m, spec.p)
        r.weights(spec.groups, spec.m, spec.d)
        log = r.array(spec.groups, spec.m)
        r.done()
        return np.concatenate([k, log[..., None]], axis=-1), "rounded_adam"
    g = np.random.default_rng(7539)
    k = g.normal(size=(spec.groups, spec.m, spec.p)) * 0.65
    return np.concatenate([k, np.zeros((*k.shape[:2], 1))], axis=-1), "calibration_seed"


def fit(book, panel, method):
    if complete(panel.name, CAP, method):
        return
    spec = kv_spec(panel, CAP, 8)
    initial, origin = start_keys(panel, spec)
    z = mass(book, panel) if method == "alternate_mass" else None
    logs, keys, banks = [], [], []
    begin = perf_counter()
    for j in range(spec.groups):
        (error, key, v), log = one_head(
            panel.x[:, j],
            panel.y[:, j],
            panel.xv[:, j],
            panel.yv[:, j],
            initial[j],
            None if z is None else z[j],
        )
        logs.append(log)
        keys.append(key)
        banks.append(v)
        print(book, method, j + 1, round(perf_counter() - begin, 3), flush=True)
    key = np.stack(keys)
    wire = kv_wire(spec, key[:, :, :-1], np.stack(banks), key[:, :, -1], CAP)
    val = restore(wire, panel.xv)
    expected = sum(min(e["validation_sse"] for e in h) for h in logs)
    if not np.isclose(np.sum((val - panel.yv) ** 2), expected, rtol=1e-9):
        raise ArithmeticError("Wire differs from selected head checkpoints")
    publish(
        panel,
        CAP,
        method,
        wire,
        {
            "writer_rrse": rrse(panel.yv, val),
            "origin": origin,
            "logs": logs,
            "seconds": perf_counter() - begin,
            "bits": 8,
            "width": spec.m,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--books", type=int, choices=BOOKS, nargs="+", default=BOOKS)
    p.add_argument("--methods", choices=ALTERNATE, nargs="+", default=ALTERNATE)
    a = p.parse_args()
    for book in a.books:
        panel = novel(book)
        for method in a.methods:
            fit(book, panel, method)
