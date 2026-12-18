"""Blind, independent scoring on test inputs. No answer keys or group graph."""

import argparse
import hashlib
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.guten import check
from src.myrtle_data import HOME, MODE, Panel
from src.myrtle_net import infer
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .myrtle_train import load, seal, start_model


def padding(model, p, output):
    # Preselect 512 examples spanning the length range. Compare the original
    # per-request prediction to the same sequence padded to 512 positions.
    ids = np.argsort(p.length, kind="stable")[np.linspace(0, len(p.length) - 1, 512, dtype=int)]
    flat = np.zeros((len(p.length), 3), "f")
    flat[p.lookup] = output
    check(np.array_equal(flat[p.lookup], output))
    extra = []
    model.eval()
    for ix in ids.reshape(-1, 8):
        v, m = p.inputs(ix, unit=512)
        check(v.shape == (8, 512))
        extra.append(np.asarray(model(mx.array(v), mx.array(m))))
    y = np.concatenate(extra)
    h = flat[ids]
    a = np.abs(h - y)
    check(np.isfinite(a).all())
    flips = h.argmax(1) != y.argmax(1)
    margin = np.diff(np.sort(h, axis=1)[:, 1:], axis=1).ravel()
    check((margin[flips] <= 2 * a.max(1)[flips] + 1e-5).all())
    return dict(
        pad_n=len(y),
        pad_flips=int(flips.sum()),
        pad_error=float(a.max()),
        changed_margin=float(margin[flips].max(initial=0)),
    )


def run(mode, action):
    seal()
    check_seals("MYRTLE-CHECK-PLAN", "MYRTLE-READ-CODE")
    if action == "verify":
        check_seals("MYRTLE-" + mode.upper() + "-VIEWS")
    if mode == "frozen":
        model, sha, _ = start_model()
        epoch = 0
    else:
        model, row = load(mode)
        sha = row["sha"]
        epoch = int(row["epoch"])
    p = Panel.load("test")
    tick = clock()
    logits = infer(model, p)
    elapsed = clock() - tick
    h = hashlib.sha256(logits.tobytes()).hexdigest()
    screen = padding(model, p, logits)
    check(logits.shape == (7240, 4, 3))
    f = HOME / (mode + "_test.npz")
    check(action == "export" or f.exists())
    view = save(f, dict(logits=logits))
    d = dict(
        mode=mode,
        epoch=epoch,
        weights=sha,
        requests=len(logits),
        sequences=len(p.length),
        tokens=len(p.ids),
        raw=h,
        sha=view,
        **screen,
        seconds=elapsed,
        peak=mx.get_peak_memory(),
    )
    name = "myrtle_" + mode + "_views"
    if action == "export":
        write(name, [d])
    (observed,) = table(name)
    for k, v in d.items():
        if k not in ("seconds", "peak"):
            check(str(v) == observed[k], k)
    print("verified", action, mode, epoch, round(elapsed, 2), screen, h, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("mode", choices=("frozen", *MODE))
    arg.add_argument("action", choices=("export", "verify"))
    args = arg.parse_args()
    run(args.mode, args.action)
