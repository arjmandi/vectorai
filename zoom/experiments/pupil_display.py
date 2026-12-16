"""Compile immutable source spans and evaluate counterfactual count views without labels."""

from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.enumeration_addresses import Surface, load, save
from src.pupil_check import CHARGES, REPORT, assessment
from src.pupil_data import HOME, queries
from src.pupil_law import MODES
from src.tally_display import checked
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .pupil_select import frozen, read, table
from .tally_select import read as large_read

FILE = HOME / "display.npz"
TRACE = HOME / "distance.npz"


def label(kind, method):
    return kind + "_" + method


def forced(data, raw, target, kind):
    trace = []
    blocks = []
    for r, (u, _), (x, h) in zip(data, raw, target, strict=True):
        scores, rows = assessment(r.x, (x[-1], h[-1]), u[-1])
        trace.append(scores)
        blocks.append(rows)
    numbers = []
    all_views = np.concatenate(blocks)
    for count in (0, 1, 2, 3):
        part = all_views[all_views[:, 0] == count] if count else all_views
        for price in CHARGES:
            z = part[part[:, 1] == price]
            stats = {
                k: int(z[:, j].sum())
                for j, k in enumerate(REPORT)
                if k not in ("price", "count", "cost")
            }
            numbers.append(
                dict(
                    kind=kind,
                    imposed=count,
                    price=price,
                    n=len(z),
                    **stats,
                    matched=z[:, 2].mean(),
                    certified=z[:, 6].mean(),
                    mean_kl=z[:, 7].mean(),
                )
            )
    scores = np.stack(trace)
    if (
        scores.shape != (len(data), 7)
        or not np.isfinite(scores).all()
        or np.any(scores[:, 0] + 1.0e-10 < scores[:, 1])
    ):
        raise ArithmeticError("Unexpected distance")
    return scores, numbers


def displays(data):
    verify("PUPIL-DISPLAY.sha256")
    (r,) = table("display")
    if (
        int(r["requests"]) != len(data)
        or r["sha256"] != digest(FILE)
        or r["trace"] != digest(TRACE)
    ):
        raise ValueError("Validation records changed")
    with np.load(TRACE) as t:
        if str(t["ids"]) != identity(data):
            raise ArithmeticError("Discrepant order")
        values = {k: t[k] for k in MODES}
    return load(FILE, identity(data), len(data)), values


def main():
    for k in ("PUPIL-DISPLAY-CODE", "PUPIL-OBSERVE-CODE", "TALLY-OBSERVED"):
        verify(k + ".sha256")
    data = queries("valid")
    surfaces = [Surface.from_request(r.x) for r in data]
    target = large_read(data, "valid", 4)
    answers = defaultdict(list)
    scores = {}
    views = []
    for kind in MODES:
        settings = frozen(kind)
        raw = read(data, "valid", kind)
        scores[kind], records = forced(data, raw, target, kind)
        views.extend(records)
        print("distances", kind, len(records), flush=True)
        for method, config in settings.items():
            for r, u, s in zip(data, raw, surfaces, strict=True):
                found, _ = checked(config, r.x, u)
                for k, spans in found.items():
                    answers[label(kind, method) + "_" + k].append(s.convert(spans))
            print("view", kind, method, len(data), flush=True)
    save(FILE, answers, identity(data))
    if load(FILE, identity(data), len(data)) != answers:
        raise ArithmeticError("Display did not round trip")
    np.savez(TRACE, ids=identity(data), **scores)
    write("pupil_views", views)
    write(
        "pupil_display",
        [dict(requests=len(data), methods=len(answers), sha256=digest(FILE), trace=digest(TRACE))],
    )


if __name__ == "__main__":
    main()
