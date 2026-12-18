"""Follow-up. Cross the original training and readout inputs. No evaluation labels here."""

import sys

import numpy as np
import torch

from src.encoder import TRAIN
from src.tokenflow import index, table, unpack

from .attribution import check, get, record, verify_plan
from .attribution_words import decode
from .common import BOOKS, OUT, token
from .inversion import fit, quantize

READS = dict(direct="identity", analytic="exact", field="learned")


def training_codes():
    check(tuple(TRAIN) == ("glass", "wild") and not set(TRAIN) & set(BOOKS))
    x = np.concatenate([token(b, "hidden") for b in TRAIN]).astype("f")
    ids = np.concatenate([token(b, "ids") for b in TRAIN])
    mu, sd = x.mean(0), np.maximum(x.std(0), 0.00001)
    codes = quantize(x, mu, sd, 3)
    del x
    # The original training pipeline applies the periodic stencil inside each title.
    boundary = len(token(TRAIN[0], "ids"))
    addr = np.concatenate([index(c, 3) for c in np.split(codes, [boundary])])
    return addr, ids


def center_probe(x, y):
    # Direct control. Ridge on slopes only, intercept exactly preserves training means.
    xa, ya = x.mean(0, dtype="d").astype("f"), y.mean(0, dtype="d").astype("f")
    z = x - xa
    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += 1e-4 * np.trace(gram) / len(gram) + 0.001
    w = np.linalg.solve(gram, z.T @ (y - ya)).astype("f")
    return np.vstack([w, ya - xa @ w])


def change_units(w, source, target, scale):
    """Transform direct test inputs to training units using training correlations of order <=2."""
    mu, sd = source
    m, s = target
    ratio = np.ones_like(s)
    if scale:
        # A constant coordinate has no scale. Map it to the target training mean.
        ratio = np.divide(s, sd, out=np.zeros_like(s), where=sd > 0)
    check(np.isfinite(ratio).all())
    slopes = w[:-1].astype("d") * ratio[:, None]
    return np.vstack([slopes, w[-1] + m @ w[:-1] - mu @ slopes]).astype("f")


def controls(weights, stats):
    for train in READS:
        w = weights[train]
        for test in READS:
            yield f"{train}_{test}", test, w
        no_intercept = w.copy()
        no_intercept[-1] = 0
        yield f"{train}_zero", "direct", no_intercept
        if train != "direct":
            for key, scale in [("mean", False), ("units", True)]:
                adjusted = change_units(w, stats["direct"], stats[train], scale)
                yield f"{train}_{key}", "direct", adjusted
    yield "direct_centered", "direct", weights["centered"]


def train_probes(vocab, mode):
    addr, ids = training_codes()
    target = vocab[ids]
    check(len(addr) == len(target) == 80859)
    weights, stats = {}, {}
    for name, method in READS.items():
        x = table(3, 33, method)[addr]
        stats[name] = (x.mean(0, dtype="d"), x.std(0, dtype="d"))
        weights[name] = fit(x, target)
        if name == "direct":
            check(np.array_equal(weights[name], get("direct_probe")["weights"]))
            weights["centered"] = center_probe(x, target)
        if name == "field":
            saved = np.load(OUT / "probe.npy")
            error = float(np.max(abs(weights[name] - saved)))
            print("maximum regenerated probe discrepancy", error, flush=True)
            check(error < 1e-4)
            # All reported cross comparisons use the actual published reader.
            weights["replica"] = weights[name]
            weights[name] = saved
        print(name, len(x), flush=True)
        del x
    record(
        "training_controls", dict(**weights, **{f"stats_{k}": v for k, v in stats.items()}), mode
    )
    return weights, stats


def run(mode):
    verify_plan()
    torch.set_num_threads(1)
    vocab = np.load(OUT / "dictionary.npy")
    weights, stats = train_probes(vocab, mode)
    for book in BOOKS:
        with np.load(OUT / f"{book}-latent.npz") as f:
            address = index(unpack(f["packed"], 3, 384), 3)
        result = {}
        for tag, test, w in controls(weights, stats):
            lookup = table(3, 33, READS[test])
            result[tag] = decode(address, lookup, w, vocab)
            print(book, tag, len(result[tag]), flush=True)
        record("cross_" + book, result, mode)


if __name__ == "__main__":
    run(sys.argv[1])
