"""One previously failed denial. Fixed 64 contextual signs versus the last 64 angular signs."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from angular_wire import read
from front_read import SHEET
from relation_assets import shared
from relation_law import posterior
from scope_sources import prepare
from sketch_flow import Observation
from sketch_geometry import frame
from sketch_wire import MODES, parse, prefix, write
from string_screen import source
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from text_constraint import alphabet, best_path

from common import save_json

BITS = 64
RULES = ("linear", "single", "frozen", "stack", "phase", "field", "long")


def plan(h, m, p, public, w, k):
    t = clock()
    base = prefix(w, k)
    pkt = read(base, p)
    q = posterior(pkt, p, public, "prior")[0]
    groups = p["groups"][pkt["g"]]
    ax = frame(m, groups, q, k)
    return base, ax, clock() - t


def grade(y, raw, where, truth, info, tok):
    good = y == raw
    h = raw[where]
    report = dict(
        correct=int(good.sum()),
        measured=int(good[where].sum()),
        extra=int(good.sum() - good[where].sum()),
        top2=int(((truth == h[:, None]).any(1)).sum()),
        support=int(all(good[a:b].all() for a, b in info["supports"])),
    )
    sites = []
    for a, b in info["spans"]["adv"]:
        sites.append(
            dict(
                j=a,
                selected=bool(a in where),
                truth=decoded(tok, raw[a:b]),
                pred=decoded(tok, y[a:b]),
            )
        )
    return dict(**report, sites=sites)


def main():
    start = clock()
    m, tok, p, _, _, _, public = shared()
    m.requires_grad_(False)
    alphabet_table = alphabet(tok)
    docs, meta = prepare(tok)
    row = json.loads(SHEET.read_text())["rows"][0]
    i, v = row["i"], row["version"]
    raw = docs["dev"][i][v]
    h = context(m, embeddings(m)[raw])
    if hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
        raise ValueError("Target changed")
    base, ax, prep = plan(h, m, p, public, source(row), BITS)
    stats = []
    for mode in MODES:
        for rule in RULES:
            t = clock()
            w, rate = write(base, h, ax, mode, rule)
            written = clock() - t
            if len(w) != row["cap"]:
                raise ValueError("Excess bytes")
            t = clock()
            pkt, b, s, style, method = parse(w, p)
            flow = Observation(m, p, pkt, public, b, s)
            setup = clock() - t
            if not np.array_equal(flow.axes.positions, ax.positions) or not np.array_equal(
                flow.axes.axis, ax.axis
            ):
                raise ValueError("Frame mismatch")
            t = clock()
            q, trace = flow.solve(method)
            z = flow.rows.numpy()
            indices, valid = best_path(q, z, alphabet_table)
            ids = z[np.arange(len(z)), indices]
            dt = clock() - t
            x = grade(
                ids, raw, ax.positions, z[ax.positions[:, None], ax.pair], meta["dev"][i], tok
            )
            hhat = context(m, embeddings(m)[ids])
            sse = float(((hhat - h) ** 2).sum(dtype="f8"))
            note = dict(
                mode=style,
                method=method,
                sha256=hashlib.sha256(w).hexdigest(),
                rate=rate,
                setup_s=setup,
                write_s=written,
                read_s=dt,
                valid=valid,
                sse=sse,
                **x,
                **trace,
            )
            print(
                style,
                method,
                x["correct"],
                x["measured"],
                x["sites"][0]["pred"],
                round(dt, 2),
                round(clock() - start, 1),
                flush=True,
            )
            stats.append(note)
            del flow
    save_json(
        ROOT / "sketch-probe.json",
        dict(
            i=i,
            version=v,
            cap=row["cap"],
            center=row["center"],
            observations=BITS,
            prep_s=prep,
            rows=stats,
            time_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
