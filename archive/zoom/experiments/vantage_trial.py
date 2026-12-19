"""Run a serial and packed forward pass. No request in this program has a label."""

import random
import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.folio_build import timed
from src.folio_data import digest, pack
from src.folio_reader import restore, tokens
from src.folio_run import device
from src.vantage_data import articles, require, write
from src.vantage_log import check, permute, positions, read, restore_order, save
from src.vantage_reader import compare, fixed, layout, packed_block, prepare, project, serial
from src.vantage_vote import FIXED, GROUP, LIMIT, Election
from src.velocity_store import check_seals
from src.velocity_trace import arrays, trajectory

from .council_fit import readout
from .velocity_select import load_models


def election():
    choice, params = readout()
    gates, _ = load_models()
    return Election(gates, params, choice["rules"])


def try_siblings(net, banks, tails):
    """Same shapes. Perturb alternate requests. Require bitwise stability of their neighbors."""
    edges, mask = layout(banks[0].length, list(map(len, tails)))
    where = mx.array([j - 1 for j in edges[1:]], dtype=mx.int32)

    def evaluate(group):
        h = net.model.embed_tokens(tokens([q for t in group for q in t]))
        for layer, bank in zip(net.layers, banks, strict=True):
            h = packed_block(layer, bank, h, edges, mask)
        z = project(net, mx.take(h, where, axis=1))
        mx.eval(z)
        return np.asarray(z)

    full = evaluate(tails)
    gap = 0.0
    for target in (0, 1):
        changed = [
            t if i % 2 == target else [(v + 39) % 1024 for v in t] for i, t in enumerate(tails)
        ]
        alt = evaluate(changed)
        gap = max(gap, float(abs(full[target::2] - alt[target::2]).max()))
    return gap


def run(net, article, voter):
    mx.clear_cache()
    mx.reset_peak_memory()
    prefix = article.prefix()
    allocations = {}
    fees = []
    for d in permute(random.Random(article.seed), (LIMIT, 36)):
        bank, elapsed = timed(prepare, net, prefix, d)
        allocations[d] = bank
        fees.append(dict(layers=d, seconds=elapsed, bytes=sum(b.size for b in bank)))
        print(article.name, "archive", d, round(elapsed, 3), flush=True)
    native, native_fee = timed(restore, allocations[36])
    count, verified = timed(compare, allocations[LIMIT], allocations[36])
    header = digest(pack(fees))
    print(article.name, "writers", header, count, flush=True)
    # First access to request content or lengths.
    tails = article.tails()
    _, order = restore_order(article.seed, len(tails))
    rows = []
    for queued, a, b, slot, k in order:
        if queued:
            d = LIMIT if k in FIXED else 36
            group, seconds = timed(fixed, net, allocations[d], tails[a:b], k, voter, packed=True)
            z, depths = group.tolist(), [d] * (b - a)
        else:
            (v, d), seconds = timed(serial, net, allocations, native, tails[a], k, voter)
            z, depths = [v], [d]
        if slot == 0:
            print(
                article.name,
                "queue" if queued else "serial",
                a,
                b,
                k,
                round(seconds, 3),
                flush=True,
            )
        rows.append(
            dict(
                queued=queued,
                start=a,
                end=b,
                slot=slot,
                reader=k,
                answer=z,
                stage=depths,
                tokens=sum(map(len, tails[a:b])),
                seconds=seconds,
            )
        )
    peak = mx.get_peak_memory()
    trace, diag = timed(lambda: arrays([trajectory(net, allocations[36], t) for t in tails]))
    gaps, validation = timed(
        lambda: [
            try_siblings(net, allocations[36], tails[a : a + GROUP])
            for a in range(0, len(tails) - 1, GROUP)
        ]
    )
    log = dict(
        article=article.name,
        doc=digest(pack(prefix)),
        questions=digest(pack(tails)),
        prefix=len(prefix),
        build=fees,
        native=native_fee,
        header=header,
        common=count,
        verify=verified,
        calls=rows,
        peak=peak,
        trace=diag,
        isolation=gaps,
        sibling=validation,
    )
    return log, trace


def main(stage):
    require(stage in ("pilot", "run", "verify"))
    proof = [
        "VANTAGE-PLAN",
        "VANTAGE-INPUTS",
        "VANTAGE-READER",
        "FOLIO-READ-CODE",
        "VELOCITY-TRAIN-CODE",
        "COUNCIL-LAW",
        "COUNCIL-CHOICE",
    ]
    if stage != "pilot":
        proof += ["VANTAGE-PILOT"]
    if stage == "verify":
        proof += ["VANTAGE-DELIVERIES"]
    check_seals(*proof)
    start = clock()
    voter = election()
    fee = clock() - start
    net = None
    launch = 0.0
    inventory = []
    cohort = articles("train")[:1] if stage == "pilot" else articles("dev")
    for article in cohort:
        dest = positions(article)[2]
        if not dest.exists():
            require(stage != "verify")
            if net is None:
                net, launch = device()
            x, t = run(net, article, voter)
            x.update(launch=launch, readouts=fee)
            save(article, x, t)
            fee = launch = 0.0
            del x, t
        x, t, r = read(article)
        _, info = check(article, voter, x, t)
        inventory.append(dict(**r, **info))
        print("verified", article.name, r["sha256"][:16], info, flush=True)
    write("pilot" if stage == "pilot" else "deliveries", inventory, stage == "verify")


if __name__ == "__main__":
    main(*sys.argv[1:])
