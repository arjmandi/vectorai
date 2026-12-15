"""Choose and store every linked screen without reading a source label."""

import sys
import time

import numpy as np

from src.data import RESULTS
from src.gallery_policy import menu

from .common import write
from .gallery_data import FEES, RULES, limits, questions
from .window_address import DECISION
from .window_grade import frozen

FILE = RESULTS / "gallery_choices.npz"


def pick(data, fee, cap):
    start = time.perf_counter_ns()
    rows, upper, track = menu(data, fee, cap)
    stop = time.perf_counter_ns()
    if tuple(rows) != RULES:
        raise ArithmeticError("Method order")
    mask = np.stack([r.show[:, data.positions] for r in rows.values()])
    take = np.zeros((*mask.shape[:2], 512), bool)
    take[:, :, : len(data.positions)] = mask
    average = np.array([np.sum(np.diff(track.count) > 1), np.max(np.diff(track.count))])
    return dict(
        mask=np.packbits(take, axis=2),
        gain=np.stack([r.gain for r in rows.values()]),
        words=np.stack([r.words for r in rows.values()]),
        runs=np.stack([r.runs for r in rows.values()]),
        paid=np.stack([r.paid for r in rows.values()]),
        upper=upper,
        blocks=average,
        groups=len(track.count) - 1,
    ), stop - start


def run(smoke):
    begin = time.perf_counter()
    first = frozen(DECISION, "PLANS")
    original = [tuple(row) for row in zip(first["book"], first["index"], strict=True)]
    caps = limits()
    cases = []
    timing = []
    for j, i, data in questions(smoke):
        if (j, i) != original[len(cases)]:
            raise ArithmeticError("Question order")
        views = []
        for fee in FEES:
            r, elapsed = pick(data, fee, caps)
            timing.append(dict(book=j, index=i, fee=fee, items=len(data.positions), ns=elapsed))
            views.append(r)
        if not np.all(views[0]["mask"][1] == views[0]["mask"][3]):
            raise ArithmeticError("With no fee the two rankings must be the same")
        result = {k: np.stack([v[k] for v in views]) for k in views[0]}
        cases.append(dict(book=j, index=i, **result))
        if i % 50 == 0:
            print(j, i, len(cases), round(time.perf_counter() - begin, 3), flush=True)
    if smoke:
        return
    if len(cases) != len(original):
        raise ArithmeticError("Missing tests")
    out = {k: np.stack([c[k] for c in cases]) for k in cases[0]}
    out.update(dict(rule=RULES, fee=FEES, limit=caps))
    if FILE.exists():
        with np.load(FILE) as old:
            if any(not np.array_equal(old[k], v) for k, v in out.items()):
                raise ArithmeticError("Linked display changed")
    else:
        np.savez_compressed(FILE, **out)
    write("gallery_prepare", timing)
    print("sealed", len(cases), round(time.perf_counter() - begin, 3), flush=True)


if __name__ == "__main__":
    run("smoke" in sys.argv)
