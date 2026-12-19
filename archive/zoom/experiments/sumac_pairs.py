"""Seal supplied-pair addresses before the separate answer comparison."""

import sys
import time

import mlx.core as mx
import numpy as np

from src.rowan import check
from src.rowan_data import digest
from src.sumac import MODES
from src.sumac_data import HOME, checkpoint, table
from src.sumac_net import Reader, inputs
from src.sumac_pairs import SIZES, Panel, decisions, inventory, original
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def reader(mode):
    rows = table("sumac_" + mode)
    row = min(rows, key=lambda t: float(t["loss"]))
    path = checkpoint(mode)
    check(row["sha"] == rows[-1]["sha"] == digest(path))
    model = Reader(mode)
    model.load_weights(str(path))
    model.eval()
    mx.eval(model.parameters())
    return model


def forward(p, model, mode, drop):
    name = "coarse" + str(drop) if drop else mode
    out = {}
    filled = np.zeros(len(p.ask), "i")
    for ix in p.sorted():
        raw = p.memory.inputs(p.ask[ix], p.addr[ix])
        y, s = model(*inputs(raw), drop=drop)
        mx.eval(y, s)
        block = decisions(np.asarray(y), np.asarray(s), raw[-1], p.lengths[ix], name)
        for k, r in block.items():
            if k not in out:
                out[k] = np.zeros((len(filled), 3), "d")
            out[k][ix] = r
        filled[ix] += 1
    check((filled == 1).all())
    return out


def path(name):
    check(name in SIZES)
    return HOME / (name + "_pairs.npz")


def evaluate(name, models):
    panel = Panel.load(name)
    estimates = original(panel)
    for mode, model in models.items():
        for drop in range(5) if mode == "solve" else [0]:
            estimates.update(forward(panel, model, mode, drop))
    names = inventory(name)
    check(set(estimates) == set(names))
    values = np.stack([estimates[k] for k in names])
    check(np.isfinite(values).all())
    a, b = values[:, :, 0], values[:, :, 1]
    check(
        (a == np.floor(a)).all()
        and (b == np.floor(b)).all()
        and (a >= 0).all()
        and (a < b).all()
        and (b <= panel.lengths).all()
        and (b - a <= 30).all()
    )
    sha = save(
        path(name), dict(methods=np.array(names), values=values, ask=panel.ask, addr=panel.addr)
    )
    return dict(
        name=name,
        n=len(panel.ask) // 2,
        methods=len(names),
        words=panel.lengths.sum(),
        bytes=path(name).stat().st_size,
        sha=sha,
    )


def run(action):
    check(action in ("export", "verify"))
    mx.set_cache_limit(160 * 1024**2)
    check_seals(
        "SUMAC-CHECK-PLAN",
        "SUMAC-CHECK-CODE",
        "SUMAC-NET",
        "SUMAC-REFERENCE",
        "HEMLOCK-TUNE",
        "HEMLOCK-CHECK",
        *["SUMAC-" + k.upper() + "-TRAINED" for k in MODES],
    )
    if action == "verify":
        check_seals("SUMAC-PAIRS")
    models = {k: reader(k) for k in MODES}
    entries = []
    t = time.perf_counter()
    for name in SIZES:
        check(action != "verify" or path(name).exists())
        row = evaluate(name, models)
        entries.append(row)
        print(
            name,
            row["n"],
            row["methods"],
            round(time.perf_counter() - t, 3),
            mx.get_peak_memory(),
            flush=True,
        )
    if action == "export":
        write("sumac_pairs", entries)
    check([{k: str(v) for k, v in row.items()} for row in entries] == table("sumac_pairs"))
    print("verified", action)


if __name__ == "__main__":
    run(*sys.argv[1:])
