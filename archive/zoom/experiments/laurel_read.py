"""Replay both original baselines alongside the two training objectives."""

import sys

import mlx.core as mx
import numpy as np

from src.aspen import SAMPLES
from src.data import CACHE
from src.laurel import HOME, MENU, READERS, TRAIN
from src.laurel_device import load
from src.net import Net
from src.pine_data import Book, receipt
from src.poplar import MENU as PRIOR
from src.rowan import check
from src.rowan_data import digest
from src.velocity_store import check_seals

from .pine_read import models
from .poplar_read import record


def repeat(stage, ask, addr, answer):
    p = CACHE / "poplar" / (stage + ".npz")
    check(digest(p) == receipt("poplar_" + stage + "_reads")[0]["sha256"])
    with np.load(p) as f:
        check(np.array_equal(ask, f["ask"]) and np.array_equal(addr, f["addr"]))
        old = f["answer"]
    for j, key in enumerate(MENU):
        check(np.array_equal(answer[j, :2], old[PRIOR.index(key)]))
    return len(ask) * 2 * len(MENU)


def run(stage):
    check(stage in SAMPLES)
    check_seals(
        "LAUREL-CORE",
        "LAUREL-DEVICE",
        "LAUREL-FIT-CODE",
        "LAUREL-READ-CODE",
        "LAUREL-FURTHER-FIT",
        "LAUREL-LEGAL-FIT",
        "POPLAR-" + stage.upper(),
        "POPLAR-CORE",
        "POPLAR-READ-CODE",
        "POPLAR-DEVICE",
        "PINE-FIT",
        "LAUREL-PLAN",
    )
    if stage != "pilot":
        check_seals("LAUREL-PILOT")
    if stage == "check":
        check_seals("LAUREL-TUNE")
    mx.set_cache_limit(160 * 1024**2)
    nets = list(models(False))
    for k in TRAIN:
        net = Net("reader")
        load(net, k, False)
        nets.append(net)
    check(len(nets) == len(READERS))
    record(
        stage, Book.load("tune" if stage == "pilot" else stage), nets, MENU, HOME, "laurel", repeat
    )


if __name__ == "__main__":
    run(sys.argv[1])
