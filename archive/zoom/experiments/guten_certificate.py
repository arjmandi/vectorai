"""Replay the exact two inspection orders and independently minimize certificate cost.

No words, model files, questions, reference answers or neural services are needed for verify.
"""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_acquire import MENU, Quote, Reader, pack, whole
from src.guten_features import PREFIXES
from src.guten_inspect import Atoms, Problem, full, inspect
from src.guten_local import local_minimum
from src.guten_rank import CANDIDATES as K
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog
from .guten_forecast import load
from .guten_reveal import DECISION, join, read
from .reader_replay import compare, records

FILE = OUT / "guten-atoms.npz"
TABLE = "guten_certificates"


def encode(p, answers):
    check(len(answers) == p.count)
    homes = np.array([len(t.spans) for t in answers])
    check((homes <= 32).all())
    rel = np.zeros((p.count, 32, 2), "i2")
    weight = np.zeros((p.count, 32), "i8")
    for j, t in enumerate(answers):
        p.verify(j, t)
        n = len(t.spans)
        delta = t.spans.astype("i8") - p.left[j]
        check((np.abs(delta) <= 512).all())
        rel[j, :n] = delta
        weight[j, :n] = t.weight
    return dict(left=p.left, width=p.right - p.left, cap=p.cap, offset=rel, amount=weight)


def decode(row, n):
    check(set(row) == {"left", "width", "cap", "offset", "amount"})
    p = Problem(row["left"], row["left"] + row["width"], row["cap"], n)
    check(row["offset"].shape == (p.count, 32, 2) and row["amount"].shape == (p.count, 32))
    check((row["amount"] >= 0).all() and (np.abs(row["offset"].astype("i4")) <= 512).all())
    answers = []
    for j, (offset, w) in enumerate(zip(row["offset"], row["amount"], strict=True)):
        active = w > 0
        check(not ((~active[:-1]) & active[1:]).any() and not offset[~active].any())
        t = Atoms(offset[active].astype("i4") + p.left[j], w[active])
        answers.append(p.verify(j, t))
    return p, tuple(answers)


def emit(selected):
    check(not FILE.exists())
    content = []
    for m in catalog("test"):
        z, _ = load(m)
        cases = []
        for i in range(len(z["left"])):
            p = Quote.from_bank(z, i, int(m["words"])).problem(selected)
            entire, _ = whole(p, Reader(z, i))
            cases.append(encode(p, entire))
        content.append(join(cases))
    out = join(content)
    with FILE.open("xb") as h:
        np.savez_compressed(h, **out)
    print(FILE.name, FILE.stat().st_size, digest(FILE))


def verify(export):
    check_seals(
        "GUTEN-CERTIFICATE-CODE",
        "GUTEN-SESSION",
        "GUTEN-TEST-ORDERS",
        "GUTEN-INSPECTION-CHOICE",
        "GUTEN-INSPECT",
        "GUTEN-ACQUIRE",
        "GUTEN-WINDOWS",
    )
    selected = json.loads(DECISION.read_bytes())["cap"]
    if export:
        emit(selected)
    else:
        check_seals("GUTEN-CERTIFICATES")
    controls = read("test")
    ia = MENU.index("choose_" + selected)
    ib = MENU.index("prefix_" + selected)
    with np.load(FILE) as f:
        data = dict(f)
    spine = catalog("test")
    check(all(z.shape[:3] == (len(spine), 30, K) for z in data.values()))
    evidence = []
    t = clock()
    for i, m in enumerate(spine):
        peak = width = visits = worst = first_cost = second_cost = minimum_cost = same = 0
        for j in range(30):
            p, terms = decode({k: a[i, j] for k, a in data.items()}, int(m["words"]))
            target = full(terms, p.n)
            a = inspect(p, terms.__getitem__)
            b = inspect(p, terms.__getitem__, PREFIXES)
            price = controls["bill"][i, j]
            for k, record in ((ia, a), (ib, b)):
                check(record.answer.same(target))
                check(np.array_equal(controls["starts"][i, j, k], target.x))
                check(np.array_equal(controls["gain"][i, j, k], target.gain))
                check(np.array_equal(controls["ordered"][i, j, k], pack(record.order)))
                check(controls["rounds"][i, j, k] == len(record.batches))
                check(np.array_equal(record.price(price), controls["charge"][i, j, k]))
            bound = local_minimum(p, terms, price[:, 0], a.order)
            check(bound.cost == controls["bound"][i, j, 1])
            peak = max(peak, bound.peak)
            width = max(width, bound.width)
            visits += bound.tested
            worst = max(worst, bound.tested)
            first_cost += int(a.price(price)[0])
            second_cost += int(b.price(price)[0])
            minimum_cost += bound.cost
            same += int(bound.cost == a.price(price)[0])
        evidence.append(
            dict(
                book=m["book"],
                questions=30,
                cores=K,
                paths=60,
                matched=60,
                individual=first_cost,
                prefix=second_cost,
                optimal=minimum_cost,
                same=same,
                width=width,
                peak=peak,
                states=visits,
                max_states=worst,
            )
        )
        print(i + 1, m["book"], visits, round(clock() - t, 3), flush=True)
    if export:
        check(not (RESULTS / (TABLE + ".csv")).exists())
        write(TABLE, evidence)
    print("verified", compare(records(TABLE), evidence))


if __name__ == "__main__":
    check(len(sys.argv) == 2 and sys.argv[1] in ("verify", "export"))
    verify(sys.argv[1] == "export")
