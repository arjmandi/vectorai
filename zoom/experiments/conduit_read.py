"""Capture the one-exchange reader at the queue's proposal locations before policy selection."""

import gc
import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.beacon import require
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_record import digest
from src.conduit import DIM, uncertainty
from src.data import CACHE
from src.pointer import anchors
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .capacity_service import path
from .common import write
from .feather_quotes import BATCH, Encoder, attach, inputs, prepare, questions, valid
from .junction_read import HOME as PRIOR
from .junction_read import fitted, trained, verify_work
from .nearby_stream import streams
from .reader_replay import records
from .rescue_estimate import initial
from .rescue_estimate import prepare as combine
from .scout_select import features

HOME = CACHE / "conduit"


def addresses(w):
    panel = w.panel
    if panel == "tune":
        return w.queries(True), np.tile(np.arange(8), len(w.ids))
    if panel == "check":
        pair = initial(w.y, streams(panel, w.y, {}), features(panel, w.y))
        j = combine(pair, 0.75, 1.0).values["source"].argmax(1)
    else:
        row = next(s for s in records("capacity_service") if s["panel"] == panel)
        f = path(panel)
        require(digest(f) == row["action_sha"], "Unverified first choice")
        with np.load(f) as t:
            j = t["pointer"]
    return np.column_stack((w.ix, w.ids[np.arange(len(j)), j])), j


@torch.inference_mode()
def read(w, net, pilot):
    rows, j = addresses(w)
    if pilot:
        rows, j = rows[:192], j[:192]
    lengths = w.features.d.length[rows[:, 1]]
    order = np.argsort(lengths, kind="stable")
    packet = np.empty((len(j), 6))
    extra = np.empty((len(j), DIM), "f")
    work = 0
    elapsed = decoded = features_time = 0.0
    start = clock()
    for k in range(0, len(order), BATCH):
        ids = order[k : k + BATCH]
        t = clock()
        args = inputs(w.features, rows[ids])
        raw = net(*args).numpy().astype("f2")
        work += len(raw) * raw.shape[1]
        a = clock()
        packet[ids] = anchors(raw)
        b = clock()
        extra[ids] = uncertainty(raw, lengths[ids], packet[ids])
        elapsed += a - t
        decoded += b - a
        features_time += clock() - b
        if k and k % (BATCH * 400) == 0:
            print(w.panel, k, len(rows), round(clock() - start, 1), flush=True)
    total = clock() - start
    valid(packet, lengths)
    repeated = changed = 0
    if w.panel in PANELS:
        f = PRIOR / (w.panel + "-read.npz")
        row = next(s for s in records("junction_preparation") if s["panel"] == w.panel)
        require(row["sha"] == digest(f), "Unverified previous opening")
        with np.load(f) as t:
            matched = j == t["opening"][: len(j)]
            overlap = t["exchange"][: len(j)]
            repeated = int(matched.sum())
            changed = int(np.sum(matched & np.any(overlap[:, :2] != packet[:, :2], axis=1)))
    stats = dict(
        pairs=len(j),
        tokens=int(lengths.sum()),
        padded=work,
        features=DIM,
        repeated=repeated,
        changed=changed,
        forward=elapsed,
        decode=decoded,
        distribution=features_time,
        total=total,
    )
    return dict(pointer=j, packet=packet, extra=extra), stats


def main(pilot=False):
    torch.set_num_threads(1)
    trained()
    check_seals("CONDUIT-READ-PLAN", "CONDUIT-READ-CODE", "JUNCTION-READ", "CAPACITY-SERVICE")
    HOME.mkdir(exist_ok=True)
    net, seal = fitted("exchange")
    encoder = queries = None
    output = []
    for panel in ("check",) if pilot else ("tune", "check", *PANELS):
        f = HOME / (panel + "-opening.npz")
        require(pilot or not f.exists(), "Earlier quote record")
        if panel in ORIGINAL and encoder is None:
            queries = questions()
            encoder = Encoder()
            encoder.model.encoder.layer = encoder.model.encoder.layer[:9]
        w, config = prepare(panel, encoder, queries)
        verify_work(w)
        if panel in ORIGINAL:
            attach(w.features, *w.features.ports)
            del w.features.ports
        arrays, stats = read(w, net, pilot)
        print(
            panel,
            stats["pairs"],
            stats["repeated"],
            stats["changed"],
            round(stats["total"], 3),
            flush=True,
        )
        if not pilot:
            with f.open("xb") as h:
                np.savez_compressed(h, **arrays)
            output.append(
                dict(
                    panel=panel,
                    n=len(w.ids),
                    setup=config["setup"],
                    **stats,
                    weights=seal,
                    sha=digest(f),
                    bytes=f.stat().st_size,
                )
            )
        del arrays, w
        gc.collect()
    if not pilot:
        write("conduit_openings", output)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
