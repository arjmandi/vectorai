"""Use shared ninth-layer features to produce the proposals at the preselected locations."""

import gc
import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.beacon import locate, require
from src.beacon_record import digest
from src.conduit import DIM, uncertainty
from src.pointer import anchors
from src.squadshifts import PANELS
from src.squadshifts_observe import LIGHT, Replies, State, folder
from src.velocity_store import check_seals

from .common import write
from .dividend_estimate import models
from .feather_quotes import BATCH, Request, Table, inputs, reader, valid
from .junction_read import fitted
from .overtake_select import law
from .reader_replay import records
from .squadshifts_menu import control


def source(panel):
    if panel == "design":
        import orjson

        return orjson.loads((folder(panel).parent / "design.json").read_bytes())
    return next(r for r in records("squadshifts_device") if r["panel"] == panel)


def prepare(state, tokens):
    w = state.words
    values = np.concatenate((state.code, state.terms.astype("f2")), axis=1)
    p = Request(
        Table(state.query, w.question, w.qp, state.reference), Table(values, w.document, w.dp)
    )
    p.term = torch.from_numpy(tokens.q)
    p.gate = torch.from_numpy(tokens.g)
    return p


@torch.inference_mode()
def propose(name, net, p, rows):
    lengths = p.d.length[rows[:, 1]]
    order = np.argsort(lengths, kind="stable")
    packet = np.empty((len(rows), 6))
    extra = np.empty((len(rows), DIM), "f") if name == "exchange" else None
    work = 0
    elapsed = decoded = features = 0.0
    start = clock()
    for k in range(0, len(order), BATCH):
        ids = order[k : k + BATCH]
        t = clock()
        raw = net(*inputs(p, rows[ids])).numpy().astype("f2")
        a = clock()
        work += len(raw) * raw.shape[1]
        packet[ids] = anchors(raw)
        b = clock()
        if extra is not None:
            extra[ids] = uncertainty(raw, lengths[ids], packet[ids])
        elapsed += a - t
        decoded += b - a
        features += clock() - b
    valid(packet, lengths)
    return (
        packet,
        extra,
        dict(
            reader=name,
            pairs=len(rows),
            tokens=int(lengths.sum()),
            padded=work,
            forward=elapsed,
            decode=decoded,
            distribution=features,
            total=clock() - start,
        ),
    )


def networks():
    return {k: fitted(k) if k == "exchange" else reader(k, False) for k in LIGHT}


@torch.inference_mode()
def run(panel, s, prior, trees, nets):
    start = clock()
    y, w = s.y, s.words
    tokens = s.inputs()
    p = prepare(s, tokens)
    t = clock()
    maps = tokens.analyze(y, w.addresses)
    a = clock()
    base = control(y, w, maps, prior, trees)
    j = base.p.argmax(1)
    lead = locate(y)
    i = np.arange(len(j))
    different = np.flatnonzero(j != lead)
    rows = np.column_stack((i, w.addresses[i, j]))
    other = np.column_stack((different, w.addresses[different, lead[different]]))
    record = dict(pointer=j, maps=maps)
    work = []
    b = clock()
    for name in LIGHT:
        net, identity = nets[name]
        result, extra, cost = propose(name, net, p, rows)
        record[name] = result
        work.append(dict(panel=panel, site="probability", weights=identity, **cost))
        if name == "exchange":
            record["extra"] = extra
        else:
            completion = result.copy()
            if len(different):
                correction, _, more = propose(name, net, p, other)
                completion[different] = correction
                work.append(dict(panel=panel, site="different_locator", weights=identity, **more))
            record[name + "_locator"] = completion
        print(panel, name, len(j), len(different), round(clock() - start, 3), flush=True)
    view = Replies(y, record)
    require(
        np.array_equal(view.j, base.p.argmax(1))
        and np.array_equal(view.lead, base.x.leader)
        and sum(v["pairs"] for v in work) == 3 * len(j) + 2 * len(different),
        "Incomplete controls",
    )
    summary = dict(
        panel=panel,
        n=len(j),
        different=len(different),
        pairs=sum(v["pairs"] for v in work),
        shared=t - start,
        geometry=a - t,
        sources=b - a,
        inference=clock() - b,
        total=clock() - start,
    )
    return record, work, summary


def main(pilot=False):
    torch.set_num_threads(1)
    check_seals(
        "SQUADSHIFTS-PLAN",
        "SQUADSHIFTS-MENU-CODE",
        "SQUADSHIFTS-PARITY",
        "SQUADSHIFTS-CAPTURE-CODE",
        "CONDUIT-READ-CODE",
        "JUNCTION-READ",
        "DIVIDEND-FIT",
    )
    if not pilot:
        check_seals("SQUADSHIFTS-CAPTURE", "SQUADSHIFTS-OPEN-CODE")
    prior, trees, nets = law(), models(), networks()
    logs, details = [], []
    for panel in ("design",) if pilot else PANELS:
        dest = folder(panel) / "proposals.npz"
        require(pilot or not dest.exists(), "Earlier response")
        state = State.load(panel, source(panel), True)
        values, work, result = run(panel, state, prior, trees, nets)
        with dest.open("wb" if pilot else "xb") as h:
            np.savez(h, **values)
        logs.append(dict(**result, sha=digest(dest), size=dest.stat().st_size))
        details.extend(work)
        del state, values
        gc.collect()
    if not pilot:
        write("squadshifts_proposals", logs)
        write("squadshifts_openings", details)


if __name__ == "__main__":
    require(sys.argv[1:] in ([], ["pilot"]), "Usage: [pilot]")
    main(len(sys.argv) == 2)
