"""Does reliability-aware decoder training restore words lost in compression?"""

import json
import tempfile
from pathlib import Path

import numpy as np
from common import OUTPUT, digest, save_array, save_csv, verify
from lexical_data import HELD, TRAIN, UNEMBED, centroids, classifier, hidden, infer, labels, states
from lexical_isolate import run
from lexical_read import decode
from lexical_score import (
    ARMS,
    BASES,
    CANDIDATES,
    DRAWS,
    SEED,
    bootstrap,
    chapter_data,
    grade,
    record,
    truth,
)
from static import rrse

KINDS = ("refitted", "ridge")


def discriminant(z, y, vocab):
    idx, group, count, center = centroids(z, y)
    residual = z - center[group]
    cov = residual.T @ residual / len(z)
    precision = np.linalg.inv(cov + np.eye(len(cov)) * (np.trace(cov) / len(cov)) * 0.05)
    w = precision @ center.T
    b = -0.5 * (center.T * w).sum(axis=0) + np.log(count / count.sum())
    return matrix(idx, w, b, vocab)


def matrix(idx, w, b, vocab):
    out = np.zeros((len(w) + 1, vocab), dtype="<f4")
    out[-1, :] = -1e8
    out[:-1, idx], out[-1, idx] = w, b
    if not np.isfinite(out).all() or np.any(out[-1, idx] <= -1e7):
        raise ValueError("Invalid training coefficients")
    return out


def ridge(z, y, vocab):
    idx, _, count, center = centroids(z, y)
    mean = z.mean(axis=0)
    gram = (z - mean).T @ (z - mean)
    penalty = np.eye(len(gram)) * (0.002 * np.trace(gram) / len(gram) + 1e-14)
    cross = (center - mean).T * count[None, :]
    w = np.linalg.solve(gram + penalty, cross)
    b = count / len(y) - mean @ w
    return matrix(idx, w, b, vocab)


def shadow(book, method, cap):
    wire, prior, log = record(book, method, cap)
    bank = None
    if prior and prior.suffix == ".npz":
        with np.load(prior) as weights:
            bank = dict(weights)
    elif prior:
        bank = np.load(prior)
    z = decode(wire, bank)
    np.testing.assert_allclose(rrse(states(book), z), log["writer_rrse"], atol=2e-10)
    return z, log["sha256"]


def pair_diagnostic(z, target):
    # Positive margins favor the correct target. A tie receives half credit.
    n = len(z)
    idx = (np.arange(n) + n // 2) % n
    diff = target - target[idx]

    def score(a):
        return 100 * float(np.mean((a > 0) + 0.5 * (a == 0)))

    return {
        "single_pct": score(np.sum((2 * z - target - target[idx]) * diff, axis=1)),
        "paired_pct": score(np.sum((z - z[idx]) * diff, axis=1)),
        "energy_ratio": float(np.linalg.norm(z) / np.linalg.norm(target)),
    }


def comparisons(data):
    rng = np.random.default_rng(SEED)
    parts = {}
    output = []
    for book in HELD:
        n = len(data[book]["base", "flow"])
        parts[book] = rng.multinomial(n, np.full(n, 1 / n), DRAWS).astype(float)
    for book in (*HELD, "pooled"):
        names = HELD if book == "pooled" else [book]
        weights = np.concatenate([parts[b] for b in names], axis=1)
        for k in KINDS:
            table = {m: np.concatenate([data[b][k, m] for b in names]) for m in ARMS}
            table["prior"] = np.concatenate([data[b]["base", "prior"] for b in names])
            for candidate, rival in zip(CANDIDATES, [("sine", "tanh"), ("static",)], strict=True):
                table["original"] = np.concatenate([data[b]["base", candidate] for b in names])
                for cat, controls in (
                    ("within", (*BASES, "prior")),
                    ("matched", rival),
                    ("prior", ("prior",)),
                    ("original", ("original",)),
                ):
                    output.append(
                        {
                            "book": book,
                            "head": k,
                            "group": cat,
                            **bootstrap(table, candidate, "top1", controls, weights),
                        }
                    )
    return output


def main():
    info = json.loads((OUTPUT / "lexical-shared.json").read_text())
    model = np.load(verify(UNEMBED, info[UNEMBED.name]["sha256"]))
    support = model[-1] > -1e7
    vocab = len(support)
    y = np.concatenate([labels(b) for b in TRAIN])
    counts = np.bincount(y, minlength=vocab)
    np.testing.assert_array_equal(support, counts > 0)
    x = np.concatenate([states(b) for b in TRAIN])
    np.testing.assert_array_equal(discriminant(x, y, vocab), model)
    full = discriminant(np.concatenate([hidden(b) for b in TRAIN]), y, vocab)
    data = {book: {} for book in HELD}
    grades, signals, priors, records = [], [], [], []
    ground = {book: truth(book) for book in HELD}

    def add(book, kind, key, target, z, g):
        ids, neg, groups, borders = ground[book]
        grades.append(
            {"head": kind, **grade(book, key, target, z, ids, g, neg, support[ids], borders)}
        )
        data[book][kind, key] = chapter_data(target, z, ids, g, groups)

    with tempfile.TemporaryDirectory(prefix="vde-calibration-") as work:
        head = Path(work) / "reader.npy"

        def log(name, kind, mat):
            save_array(head, mat)
            priors.append(
                {"method": name, "head": kind, "bytes": head.stat().st_size, "sha256": digest(head)}
            )

        log("raw", "full", full)
        for book in HELD:
            t = hidden(book)
            add(book, "full", "raw", t, t, infer(t, full))
            del t
        del full
        for book in HELD:
            target = states(book)
            add(
                book,
                "base",
                "prior",
                target,
                np.zeros_like(target),
                np.full(len(target), counts.argmax()),
            )
        for method in ("raw", *ARMS):
            if method == "raw":
                train = x
            else:
                parts = []
                for b in TRAIN:
                    z, sha = shadow(b, method, info[b]["cap"])
                    records.append(
                        {"book": b, "method": method, "cap": info[b]["cap"], "sha256": sha}
                    )
                    parts.append(z)
                train = np.concatenate(parts)
            for kind, fit in zip(KINDS, (classifier, lambda a, b: ridge(a, b, vocab)), strict=True):
                new = fit(train, y)
                log(method, kind, new)
                if new.nbytes != model.nbytes:
                    raise ValueError("Unequal reader size")
                for book in HELD:
                    target = states(book)
                    if method == "raw":
                        z, g = target, infer(target, new)
                    else:
                        wire, prior, rec = record(book, method, info[book]["cap"])
                        z, g, _ = run(wire, head, prior)
                        np.testing.assert_allclose(rrse(target, z), rec["writer_rrse"], atol=2e-10)
                        np.testing.assert_array_equal(g, infer(z, new))
                    add(book, kind, method, target, z, g)
                    if kind == KINDS[0]:
                        add(book, "base", method, target, z, infer(z, model))
                        signals.append(
                            {"book": book, "method": method, **pair_diagnostic(z, target)}
                        )
            print("restored", method, flush=True)
    for label, rows in [
        ("scores", grades),
        ("alignment", signals),
        ("readers", priors),
        ("shadows", records),
        ("comparisons", comparisons(data)),
    ]:
        save_csv(OUTPUT / f"readout-{label}.csv", rows)


if __name__ == "__main__":
    main()
