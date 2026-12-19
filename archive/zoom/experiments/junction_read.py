"""Read the same previously selected positions with both trained operators and interventions."""

import gc
import sys
from time import perf_counter as clock

import numpy as np
import torch
from safetensors.torch import load_file

from src.beacon import locate, require
from src.beacon_record import PANELS as ORIGINAL
from src.data import CACHE
from src.junction_net import Joint
from src.pointer import anchors
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .feather_grade import audit
from .feather_quotes import BATCH, Encoder, attach, inputs, prepare, questions, valid
from .junction_train import fingerprint, path, verify
from .nearby_data import file_digest
from .reader_replay import records

HOME = CACHE / "junction"
READERS = ("coupled", "exchange", "coupled_exchange", "exchange_coupled", "coupled_silent")


def fitted(name, pilot=False):
    require(name in READERS, "Different deployment")
    fit, _, mode = name.partition("_")
    network = Joint(fit)
    f = path(fit, pilot)
    network.load_state_dict(load_file(str(f)))
    if not pilot:
        info = records("junction_" + fit)
        require(
            {r["chosen"] for r in info} == {fingerprint(network)}
            and {r["weights"] for r in info} == {file_digest(f)},
            "Different trained weights",
        )
    if mode == "silent":
        network.refine.maximum.zero_()
    elif mode:
        network.mode = mode
    return network.eval(), file_digest(f)


def trained():
    check_seals(
        "JUNCTION-PLAN",
        "JUNCTION-CODE",
        "JUNCTION-READ-PLAN",
        "JUNCTION-FIT",
        "FEATHER-FIT",
        "FEATHER-QUOTE",
        "FEATHER-QUOTE-CODE",
        "GATHER-FIT",
        "SCOUT-INPUTS",
    )
    a = records("junction_coupled")
    verify(a, records("feather_equilibrium"))
    verify(a, records("junction_exchange"), paired=True)


@torch.inference_mode()
def measure(w, name, pilot):
    model, stamp = fitted(name, pilot)
    rows = w.queries(False)
    if pilot:
        rows = rows[:96]
    lengths = w.features.d.length[rows[:, 1]]
    order = np.argsort(lengths, kind="stable")
    start = clock()
    work = interaction = bad = 0
    elapsed = decoded = 0.0
    out = np.empty((len(rows), 6))
    for k in range(0, len(order), BATCH):
        ids = order[k : k + BATCH]
        t = clock()
        args = inputs(w.features, rows[ids])
        raw = model(*args).numpy()
        work += len(raw) * raw.shape[1]
        interaction += len(raw) * raw.shape[1] * args[0].shape[1]
        u = clock()
        elapsed += u - t
        left, right = raw[:, :, :2].argmax(1).T
        bad += int(((right < left) | (right >= left + 30)).sum())
        out[ids] = anchors(raw.astype("f2"))
        decoded += clock() - u
    total = clock() - start
    valid(out, lengths)
    report = dict(
        panel=w.panel,
        method=name,
        n=len(out),
        tokens=int(lengths.sum()),
        padded=work,
        matches=interaction,
        invalid=bad,
        forward=elapsed,
        decode=decoded,
        total=total,
        parameters=sum(t.numel() for t in model.parameters()),
        weights=stamp,
    )
    print(w.panel, name, len(rows), bad, round(total, 3), flush=True)
    return out, report


def verify_work(w):
    receipt = next(row for row in records("feather_openings") if row["panel"] == w.panel)
    y, rows, ids, ptr, slots, _ = audit(w.panel, receipt)
    require(
        all(np.array_equal(w.y[k], v) for k, v in y.items())
        and np.array_equal(rows, w.rows)
        and np.array_equal(ids, w.ids)
        and np.array_equal(ptr, w.ptr)
        and np.array_equal(slots, w.slots),
        "Different initial questions, tables or words",
    )


def main(pilot=False):
    from .junction_bound import inspect

    torch.set_num_threads(1)
    batches, intervals, counts = [], [], []
    if not pilot:
        trained()
        check_seals("JUNCTION-READ-CODE")
    HOME.mkdir(exist_ok=True, parents=True)
    encoder = requests = None
    totals = []
    prep = []
    for panel in ("check",) if pilot else PANELS:
        file = HOME / (panel + "-read.npz")
        require(pilot or not file.exists(), "Existing predictions")
        if panel in ORIGINAL and encoder is None:
            requests = questions()
            encoder = Encoder()
            encoder.model.encoder.layer = encoder.model.encoder.layer[:9]
        w, record = prepare(panel, encoder, requests)
        verify_work(w)
        if panel in ORIGINAL:
            p = w.features
            attach(p, *p.ports)
            del p.ports, p
        forecasts = dict(opening=locate(w.y), rows=w.rows, ids=w.ids)
        for name in READERS:
            forecasts[name], report = measure(w, name, pilot)
            totals.append(report)
        costs, ranges, by_first = inspect(
            w, fitted("coupled", pilot)[0], forecasts["coupled"], pilot
        )
        batches.extend(costs)
        intervals.extend(ranges)
        counts.extend(by_first)
        if not pilot:
            with file.open("xb") as f:
                np.savez_compressed(f, **forecasts)
            prep.append(dict(**record, size=file.stat().st_size, sha=file_digest(file)))
        del w, forecasts
        gc.collect()
    if not pilot:
        write("junction_bounds", intervals)
        write("junction_batches", batches)
        write("junction_first", counts)
        write("junction_compute", totals)
        write("junction_preparation", prep)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
