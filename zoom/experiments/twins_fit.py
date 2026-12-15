"""Fit six matched encoders on training data. No validation, test or answers."""

import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

from src.edge_data import digest
from src.twins_data import HOME
from src.twins_fit import Trainer, data
from src.twins_means import tables
from src.twins_model import LOSSES, Flow, join
from src.vertex_study import verify

from .common import write


def fit(role, mode):
    if role not in ("query", "document") or mode not in LOSSES:
        raise ValueError("Unknown task")
    target = HOME / (role + "-" + mode + ".safetensors")
    if target.exists():
        raise FileExistsError("Use a fresh destination")
    now = time.perf_counter()
    doc = role == "document"
    seed, source, probe, plans, rng = data(doc)
    torch.manual_seed(seed)
    net = Flow(doc)
    state = Trainer(net, join(tables()), mode, sum(map(len, plans)))
    start = time.perf_counter()
    record = []
    for j, plan in enumerate(plans, 1):
        stat = state.epoch(j, plan, source, probe, rng)
        expected = 61713 if doc else 78680
        if stat["examples"] != expected:
            raise ValueError("Missing or repeated exposures", stat["examples"], expected)
        record.append(stat)
    if state.current != state.steps or not np.isclose(record[-1]["rate"], 0.00015):
        raise ValueError("Schedule incomplete")
    elapsed = time.perf_counter() - start
    save_file(net.state_dict(), target)
    meta = dict(
        role=role,
        mode=mode,
        seed=seed,
        params=sum(v.numel() for v in net.parameters()),
        size=target.stat().st_size,
        steps=state.steps,
        seconds=elapsed,
        prepare=start - now,
        sha256=digest(target),
    )
    write("twins_" + role + "_" + mode + "_epochs", record)
    write("twins_" + role + "_" + mode + "_fit", [meta])
    print(meta, flush=True)


def main(role):
    torch.set_num_threads(1)
    for k in (
        "TWINS",
        "TWINS-TEACHER",
        "TWINS-BANK",
        "TWINS-MEANS",
        "TWINS-TABLES",
        "TWINS-FIT",
        "TWINS-PROGRAM",
    ):
        verify(k + ".sha256")
    for mode in LOSSES:
        fit(role, mode)


if __name__ == "__main__":
    main(sys.argv[1])
