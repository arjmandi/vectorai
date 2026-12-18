"""Check the extra attention operation without using outcomes or an answer key."""

import sys

import mlx.core as mx
import numpy as np

from src.guten import check
from src.hornbeam import DEPTHS, METHODS, RATES, Patch, estimate
from src.hornbeam_audit import collection, largest, reference
from src.hornbeam_device import (
    expanded,
    live_table,
    message,
    patch_values,
    restore,
    sparse,
    store_documents,
)
from src.pine_data import Book, receipt
from src.poplar import layout
from src.velocity_store import check_seals

from .common import write
from .pine_read import models


def sealed():
    check_seals(
        "HORNBEAM-PLAN",
        "HORNBEAM-READ-PLAN",
        "HORNBEAM-CORE",
        "HORNBEAM-DEVICE",
        "HORNBEAM-PROBE-CODE",
        "PINE-FIT",
        "PINE-DATA",
        "MAPLE-OFFERS",
        "PINE-INDEX-TUNE",
        "POPLAR-CORE",
        "POPLAR-DEVICE",
        "ASPEN-CORE",
        "ASPEN-DEVICE",
    )


def commit(key, rows, act):
    check(act in ("export", "verify"))
    if act == "export":
        write(key, rows)
    for old, row in zip(receipt(key), rows, strict=True):
        check(set(old) == set(row))
        for k, v in row.items():
            if k.endswith("seconds"):
                check(float(old[k]) > 0 and v > 0)
            else:
                check(old[k] == str(v), f"Changed {key} {k} {old[k]} {v}")
    print(key, act, len(rows), flush=True)


def trial(net, depth, rate, pack, path, patch, table):
    hidden = sparse(net, pack, path, depth)
    qkv = live_table(net, hidden, depth)
    old, change = patch_values(hidden, table, patch)
    check(qkv.dtype == old.dtype == change.dtype == mx.float32)
    errs = []
    for name in METHODS[1:-1]:
        real = restore(name, patch, old, change)
        expected = estimate(np.asarray(old), np.asarray(change), patch, name)
        errs.append(largest(real, expected))
    state = restore("harmonic", patch, old, change)
    kv = message(net, state, depth)
    baseline = net.att(qkv, mx.array(patch.live)[:, None, None, :])
    masked = expanded(net, qkv, kv, patch, True)
    attended = expanded(net, qkv, kv, patch)
    random = np.random.default_rng(692013).uniform(-4, 4, kv.shape).astype("f")
    perturbed = expanded(net, qkv, mx.array(random), patch, True)
    diff = dict(
        interpolation=max(errs),
        layout=largest(masked, baseline),
        hidden=largest(masked, perturbed),
        explicit=largest(attended, reference(qkv, kv, patch, net.h)),
        explicit_masked=largest(masked, reference(qkv, kv, patch, net.h, True)),
    )
    print(depth, rate, diff, flush=True)
    check(max(diff.values()) < 0.003 and diff["hidden"] == 0)
    return dict(
        depth=depth,
        rate=rate,
        pairs=len(pack.ids),
        live=patch.live.sum(),
        skipped=patch.removed.sum(),
        **diff,
    )


def run(act):
    sealed()
    book = Book.load("tune")
    d = book.data
    ix = np.arange(4)
    pack = d.batch(ix)
    pred = book.inputs(ix, pack)
    docs, ids = collection(d.passage, d.addr[ix], True)
    start, n = docs.ptr[ids], np.diff(docs.ptr)[ids]
    _, net = models(False)
    # Retain exactly the float16 parameters, including embeddings, for this check.
    original = dict(net.w)
    params = {k: v.astype(mx.float32) for k, v in original.items()}
    mx.eval(params)
    rows = []
    for depth in DEPTHS:
        net.w = original
        net.dtype = mx.float16
        table = store_documents(net, docs, depth)[0]
        net.w = params
        net.dtype = mx.float32
        for rate in RATES:
            path = layout(pack, pred, "heat", rate)
            patch = Patch.make(pack, path, start, n, depth).verify(pack, path, docs.ids)
            rows.append(trial(net, depth, rate, pack, path, patch, table))
    commit("hornbeam_probe", rows, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
