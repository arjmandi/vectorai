"""One causal follow-up, comparing two paid site policies at the same cap."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from angular_wire import read
from cavity_wire import predict
from front_read import SHEET
from relation_assets import shared
from relation_law import posterior
from scope_sources import prepare
from sketch_flow import Observation
from sketch_geometry import direct, frame
from sketch_probe import BITS, grade
from sketch_wire import MODES, parse, prefix, write
from string_screen import source
from surface_fit import ROOT
from surface_public import context, embeddings
from text_constraint import alphabet, best_path

from common import save_json

TRIALS = (
    "rescore",
    "clash_linear",
    "clash_rescore",
    "clash_single",
    "clash_frozen",
    "clash_stack",
    "clash_phase",
    "clash_field",
    "clash_long",
)


def once(pkt, p, public):
    return predict(("omit", "full", "single"), pkt, p, public)[0]


def score(m, p, public, w, transitions):
    t = clock()
    pkt, b, s, style, method = parse(w, p)
    second = once(pkt, p, public)
    flow = Observation(
        m, p, pkt, public, b, s, proposal=second if method.startswith("clash_") else None
    )
    ax = flow.axes
    setup = clock() - t
    t = clock()
    op = method.removeprefix("clash_")
    if op == "rescore":
        q = direct(second, ax, b, s)
        trace = dict(calls=0, trace=[])
    else:
        q, trace = flow.solve(op)
    z = flow.rows.numpy()
    indices, valid = best_path(q, z, transitions)
    ids = z[np.arange(len(z)), indices]
    dt = clock() - t
    note = dict(mode=style, method=method, setup_s=setup, read_s=dt, valid=valid, **trace)
    return ax, z, ids, note


def main():
    start = clock()
    m, tok, p, _, _, _, public = shared()
    m.requires_grad_(False)
    transitions = alphabet(tok)
    docs, meta = prepare(tok)
    row = json.loads(SHEET.read_text())["rows"][0]
    i, v = row["i"], row["version"]
    raw = docs["dev"][i][v]
    h = context(m, embeddings(m)[raw])
    if hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
        raise ValueError("Target changed")
    t = clock()
    base = prefix(source(row), BITS)
    pkt = read(base, p)
    q = posterior(pkt, p, public, "prior")[0]
    second = once(pkt, p, public)
    groups = p["groups"][pkt["g"]]
    mismatch = int((second.argmax(1) != q.argmax(1)).sum())
    setup = clock() - t
    plans = {}
    for policy in (True, False):
        t = clock()
        a = frame(m, groups, q, BITS, second if policy else None)
        plans[policy] = (a, clock() - t)
    stats = []
    for mode in MODES:
        for rule in TRIALS:
            ax, prep = plans[rule.startswith("clash_")]
            t = clock()
            w, rate = write(base, h, ax, mode, rule)
            written = clock() - t
            if len(w) != row["cap"]:
                raise ValueError("Incorrect cap")
            # Deliberately pass no teacher, no frame and no document to the reader.
            other, z, ids, note = score(m, p, public, w, transitions)
            if not np.array_equal(other.positions, ax.positions) or not np.array_equal(
                other.axis, ax.axis
            ):
                raise ValueError("Frame mismatch")
            x = grade(
                ids, raw, ax.positions, z[ax.positions[:, None], ax.pair], meta["dev"][i], tok
            )
            hhat = context(m, embeddings(m)[ids])
            sse = float(((hhat - h) ** 2).sum(dtype="f8"))
            note.update(
                sha256=hashlib.sha256(w).hexdigest(),
                rate=rate,
                write_s=setup + prep + written,
                sse=sse,
                **x,
            )
            print(
                mode,
                rule,
                x["correct"],
                x["measured"],
                x["sites"][0]["pred"],
                round(clock() - start, 1),
                flush=True,
            )
            stats.append(note)
    save_json(
        ROOT / "sketch-clash.json",
        dict(
            i=i,
            version=v,
            cap=row["cap"],
            center=row["center"],
            observations=BITS,
            mismatch=mismatch,
            rows=stats,
            time_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
