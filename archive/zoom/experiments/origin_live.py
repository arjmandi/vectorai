"""Fresh, interleaved timing of conditional evidence, after the common initial retrieval."""

import hashlib
import json
import sys
import time
from dataclasses import replace

import numpy as np

from src.origin_box import observed
from src.origin_law import evaluate
from src.origin_service import Schedule, execute

from .common import write
from .origin_choice import COSTS
from .origin_eval import methods, safe_load
from .origin_fit import HOME, pretrained
from .origin_tune import STEPS, resources
from .volume_data import titles


def configurations():
    p = json.loads(COSTS.read_text())
    schedule = Schedule(**p["schedule"])
    rules = methods()
    s = rules["policy"]
    a = replace(schedule, waves=STEPS[p["sparse"]["16"]])
    b = replace(schedule, waves=STEPS[p["sparse"]["512"]])
    cases = {
        "unchanged": (rules["direct"], "direct", schedule),
        "independent": (rules["by_independent"], "direct", schedule),
        "pooled": (rules["matched_pooled"], "direct", schedule),
        "one": (replace(s, depth=1), "bulk", schedule),
        "two": (replace(s, depth=2), "bulk", schedule),
        "ordinary": (rules["ordinary"], "bulk", schedule),
        "mass": (s, "mass", schedule),
        "rectangle": (s, "rectangle", schedule),
        "triangle": (s, "bulk", schedule),
        "full": (s, "full", schedule),
        "rows": (s, "rows", a),
        "sparse": (s, "sparse", a),
        "two_sparse": (replace(s, depth=2), "sparse", a),
        "wide": (replace(s, depth=32), "bulk", schedule),
        "wide_sparse": (replace(s, depth=32), "sparse", a),
        "all_starts": (replace(s, depth=512), p["exhaustive"]["512"], schedule),
        "all_sparse": (replace(s, depth=512), "sparse", b),
    }
    assert all(v.model in ("link", "prior", "independent", "pooled") for v, _, _ in cases.values())
    pairs = {
        "rectangle": "triangle",
        "full": "triangle",
        "rows": "triangle",
        "sparse": "triangle",
        "two_sparse": "two",
        "wide_sparse": "wide",
        "all_sparse": "all_starts",
    }
    return cases, pairs


def document(tag, j):
    return HOME / f"displays-{tag}-{j}.npz"


def plan(j, phase, n):
    if phase == "pilot":
        return np.arange(min(19, n))
    if phase == "smoke":
        return np.arange(min(3, n))
    if phase == "test":
        return np.arange(n)
    raise ValueError(phase)


def run(phase):
    tag = "origin_live_" + phase
    cases, pairs = configurations()
    start = time.perf_counter()
    models = pretrained(("link", "later", "independent", "hazard"))
    lm = time.perf_counter() - start
    batch = cases["full"][2].batch
    stages = titles("test") if phase == "test" else [23]
    book, bank, _ = resources(17)
    for spec, kind, schedule in cases.values():
        execute(book, models, bank, np.array([20]), spec, kind, schedule)
    times = []
    setup = []
    match = []
    for j in stages:
        book, bank, cost = resources(j)
        setup.append(dict(book=j, models=lm if j == stages[0] else 0.0, **cost))
        indices = plan(j, phase, book.n)
        ref = safe_load(j)
        label = {}
        # Produce references outside the measured path on previously held responses.
        for key in ("two", "triangle", "wide", "ordinary", "independent", "unchanged", "pooled"):
            label[key] = observed(
                evaluate(ref, cases[key][0])[indices], book.words[book.rank[indices]]
            )
        del ref
        recorded = {k: [] for k in cases}
        for start in range(0, len(indices), batch):
            sel = indices[start : start + batch]
            visit = list(cases)
            np.random.default_rng(411390 + j * 1000 + start).shuffle(visit)
            digest = {}
            for serial, key in enumerate(visit):
                spec, kind, schedule = cases[key]
                c, u, text = execute(book, models, bank, sel, spec, kind, schedule)
                recorded[key].append(u.show)
                digest[key] = hashlib.sha256(text).hexdigest()
                times.append(
                    dict(
                        book=j,
                        start=start,
                        n=len(sel),
                        serial=serial,
                        method=key,
                        kind=kind,
                        depth=spec.depth,
                        digest=digest[key],
                        **c,
                    )
                )
            for alt, base in pairs.items():
                a = recorded[alt][-1]
                b = recorded[base][-1]
                same = digest[alt] == digest[base]
                match.append(
                    dict(
                        book=j,
                        start=start,
                        n=len(sel),
                        method=alt,
                        base=base,
                        views=a.shape[0] * a.shape[1],
                        diff=(a != b).any(2).sum(),
                        text=int(same),
                    )
                )
                if not same or np.any(a != b):
                    raise ArithmeticError(
                        f"Exact method changed a membership or its source for {alt} at {j}, {start}"
                    )
            if start % (4 * batch) == 0:
                print(j, start, round(sum(t["total"] for t in times[-len(visit) :]), 3), flush=True)
        for k, v in recorded.items():
            r = np.concatenate(v)
            if k in label:
                match.append(
                    dict(
                        book=j,
                        start=-1,
                        n=len(indices),
                        method=k,
                        base="reference",
                        views=len(indices) * r.shape[1],
                        diff=(r != label[k]).any(2).sum(),
                        text=-1,
                    )
                )
                if not np.array_equal(r, label[k]):
                    raise ArithmeticError(f"Native reference changed for {j} {k}")
            recorded[k] = np.packbits(r, axis=2)
        np.savez(document(tag, j), indices=indices, **recorded)
        for name, rows in [("_blocks", times), ("_parity", match), ("_setup", setup)]:
            write(tag + name, rows)
        print("saved", j, len(indices), len(times), flush=True)


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        assert phase in ("smoke", "pilot", "test")
        run(phase)
