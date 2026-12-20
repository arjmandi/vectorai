"""Audit first choices for locked global schedules on seen development pairs."""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from angular_bias import angular, inputs
from counter_data import split
from counter_reader import compatible
from protected_map import RULES, VARIANTS, Protected
from protected_wire import ARMS, flat, unpack, wrap
from relation_assets import shared
from relation_order import shortest
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from zone_planes import PLANS
from zone_screen import CAPS, GLOBAL
from zone_wire import tag, write

from common import digest, save_json


def identity(w):
    return hashlib.sha256(w).hexdigest()


def write_all(h, m, p, d, cap):
    start = clock()
    g, x, _ = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    order = shortest(g, p)
    before = clock() - start
    cases = []
    for j in GLOBAL:
        t = clock()
        packet, rate = write(p, g, x, cap, *PLANS[j], region=order)
        cases.append((j, tag(packet, "field", False), rate, before + clock() - t))
    return cases


@torch.inference_mode()
def restore(w, p, public):
    rule, operation, pkt = unpack(w, p)
    match = torch.from_numpy(compatible(p, pkt))
    system = Protected(pkt, p, public, match)
    choices, distribution, audit = system.evaluate(rule, operation)
    truth_free_mask = system.fixed[:, 0].numpy().copy()
    candidates = system.rows

    def select(offsets):
        return candidates.gather(1, offsets.reshape(-1, 1))[:, 0].numpy().copy()

    ids = select(choices)
    local = select(system.top)
    if not ids.all() or not local.all():
        raise ValueError("Null choice")
    if operation in ("protect", "hold") and audit["excess"] > 1.0e-6:
        raise ValueError("Constraint violation above tolerance")
    return ids, local, truth_free_mask, audit


def read_all(base, p, public):
    output = {}
    fixed = local = None
    for name in ARMS:
        start = clock()
        w = wrap(base, *name)
        if flat(w) != (name, base) or len(w) != len(base):
            raise ValueError("Record changed")
        written = clock() - start
        t = clock()
        ids, y, z, audit = restore(w, p, public)
        elapsed = clock() - t
        if fixed is not None and (not np.array_equal(fixed, z) or not np.array_equal(local, y)):
            raise ValueError("Inconsistent local set")
        fixed, local = z, y
        output[name] = (ids, dict(sha256=identity(w), seconds=elapsed, tag_s=written, **audit))
    return output, local, fixed


def compare(ids, ref, y, mask):
    return dict(
        changed=int(np.count_nonzero((ids != ref) & mask)),
        gained=int(np.count_nonzero((ids == y) & (ref != y) & mask)),
        lost=int(np.count_nonzero((ids != y) & (ref == y) & mask)),
    )


def grade(tok, doc, metadata, reference, measured):
    out, local, fixed = measured
    y = doc.ids
    sites = metadata["positions"]
    if y.shape != fixed.shape or len(reference["sites"]) != len(sites):
        raise ValueError("Invalid source dimensions")

    def word(v, j):
        return decoded(tok, v[j : j + 1])

    mistakes = [
        dict(pos=int(t), required=word(y, t), local=word(local, t))
        for t in np.flatnonzero(fixed & (local != y))
    ]
    rows = []
    for rule in RULES:
        ref = out[(rule, "free")][0]
        last = out[(rule, "last")][0]
        if not np.array_equal(last, np.where(fixed, local, ref)):
            raise ValueError("Terminal intervention changed other rows")
        if int((ref == y).sum()) != reference["all_correct"][rule]:
            raise ValueError("Original correctness mismatch")
        for j, s in zip(sites, reference["sites"], strict=True):
            if s["position"] != j or (ref[j] == y[j]) != (rule in s["hits"]):
                raise ValueError("Prior edit accuracy changed")
        for k in VARIANTS:
            ids, info = out[(rule, k)]
            if k in ("protect", "hold") and not np.array_equal(ids[fixed], last[fixed]):
                raise ValueError("Protected winner displaced")
            if (
                rule in ("single", "frozen")
                and k in ("protect", "hold")
                and not np.array_equal(ids, last)
            ):
                raise ValueError("A one-evaluation intervention affected another recipient")

            def example(t, ref=ref, ids=ids):
                return dict(
                    pos=int(t),
                    required=word(y, t),
                    free=word(ref, t),
                    chosen=word(ids, t),
                    fixed=bool(fixed[t]),
                    edited=t in sites,
                )

            history = [example(j) for j in np.flatnonzero(ids != ref)]
            rows.append(
                dict(
                    rule=rule,
                    operation=k,
                    correct=int((ids == y).sum()),
                    protected_correct=int(((ids == y) & fixed).sum()),
                    other_correct=int(((ids == y) & ~fixed).sum()),
                    sites=(ids[sites] == y[sites]).astype(int).tolist(),
                    fixed=compare(ids, ref, y, fixed),
                    other=compare(ids, ref, y, ~fixed),
                    changes=history,
                    **info,
                )
            )
    return dict(
        count=int(fixed.sum()), bad=mistakes, local_correct=int((local == y).sum()), arms=rows
    )


def run(pilot):
    t = clock()
    torch.set_num_threads(1)
    assets = shared()
    m, tok, p, d, _, _, public = assets
    docs, spec = split(tok)
    name = "pilot" if pilot else "dev"
    source = ROOT / f"zone-{name}-plans.json"
    baseline = json.loads(source.read_text())
    folder = ROOT / f"protected-{name}"
    folder.mkdir(exist_ok=True)
    records = []
    n = 1 if pilot else len(docs["dev"])
    if (
        n != baseline["pairs"]
        or baseline["plans"] != [list(row) for row in PLANS]
        or GLOBAL != [0, 1, 6, 7]
    ):
        raise ValueError("Changed plans")
    for i, pair in enumerate(docs["dev"][:n]):
        for cap in CAPS:
            for side, doc in zip(("before", "after"), pair, strict=True):
                ix = len(records)
                ref = baseline["cases"][ix]
                path = folder / f"{i:02}-{cap}-{side}.json"
                if (i, cap, side, doc.uid) != (ref["i"], ref["cap"], ref["side"], ref["uid"]):
                    raise ValueError("Changed source order")
                stamp = dict(
                    i=i, side=side, cap=cap, uid=doc.uid, n=len(doc.ids), reference=digest(source)
                )
                if not path.exists():
                    start = clock()
                    h = context(m, embeddings(m)[doc.ids])
                    encoder = clock() - start
                    if identity(h.tobytes()) != ref["input"]:
                        raise ValueError("Changed target")
                    cases = write_all(h, m, p, d, cap)
                    done = []
                    for j, record, rate, seconds in cases:
                        check = ref["plans"][j]
                        if (
                            check["j"] != j
                            or identity(record) != check["sha256"]
                            or rate != check["rate"]
                            or len(record) != cap
                        ):
                            raise ValueError("Changed acquisition")
                        measured = read_all(record, p, public)
                        truth = grade(tok, doc, spec["dev"]["rows"][i], check, measured)
                        done.append(
                            dict(j=j, sha256=identity(record), rate=rate, write_s=seconds, **truth)
                        )
                    buf = path.with_suffix(".part")
                    save_json(
                        buf,
                        dict(
                            **stamp,
                            encoder_s=encoder,
                            plans=done,
                            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        ),
                    )
                    buf.replace(path)
                entry = json.loads(path.read_text())
                if (
                    any(entry[k] != v for k, v in stamp.items())
                    or [r["j"] for r in entry["plans"]] != GLOBAL
                ):
                    raise ValueError("Incomplete source")
                records.append(dict(path=path.name, sha256=digest(path)))
                print(name, len(records), n * 4, i, cap, side, round(clock() - t, 1), flush=True)
    save_json(
        ROOT / f"protected-{name}-check.json",
        dict(
            files=records,
            elapsed=clock() - t,
            pairs=n,
            program={
                s: digest(ROOT / s)
                for s in ("protected_map.py", "protected_wire.py", "protected_run.py")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args().pilot)
