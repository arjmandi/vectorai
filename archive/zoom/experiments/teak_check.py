"""A partition and a lower bound that can be audited without an optimizer or a reader."""

import sys
from collections import defaultdict
from hashlib import sha256

import numpy as np

from src.pine_data import receipt
from src.rowan import check
from src.teak import FACTOR, Case, certificate
from src.velocity_store import check_seals

from .common import write
from .sequoia_cost import full, ledger, profiles

F = 0.4375
B = 32
A = 8
N = 2048
SHAPES = ("shapes", "groups", "bids", "stages", "summary")


def pick(records, **kwargs):
    return [r for r in records if all(r[k] == str(v) for k, v in kwargs.items())]


def text(row):
    return {k: str(v) for k, v in row.items()}


def code(group):
    return ".".join(str(int(v)) for v in group)


def decode(s):
    return tuple(int(v) for v in s.split("."))


def search(case, base, primary):
    from src.teak_warm import Engine, descend

    e = Engine(case)
    r = e.root(256)
    order, value, _ = descend(e, 190 if primary else 60, base)
    check(order is not None and value >= r["lower"])
    return order, r["bids"]


def stage_solution(s, base, head, flat, data, checking):
    c = Case(s.rounded, s.t, flat, B)
    orders, fees, _ = s.candidates(base, B)
    select = dict(**head, depth=s.t)
    if checking:
        groups = pick(data["groups"], **select)
        order = np.array([i for r in groups for i in decode(r["members"])], dtype=np.int64)
        bids = [
            (decode(r["thresholds"]), int(r["multiplier"])) for r in pick(data["bids"], **select)
        ]
    else:
        order, bids = search(c, orders["repair"], head["stage"] == "check" and not flat)
    # This is the entire numerical proof. The solver is not consulted here.
    high = s.work(order, B)
    cost = c.charge(order)
    low, common = certificate(c, bids)
    low += s.constant
    check(high == cost + s.constant and s.ideal <= low <= high <= fees["repair"])
    r = dict(
        **select,
        n=c.groups,
        rows=c.demand.shape[0],
        columns=c.demand.shape[1],
        boxes=len(c.boxes),
        cuts=len(bids),
        offset=c.units[0],
        unit=c.units[1],
        factor=FACTOR,
        slack=common,
        fixed=s.constant,
        lower=low,
        upper=high,
        repair=fees["repair"],
        gap=high / low - 1,
    )
    groups = []
    for j, g in enumerate(order.reshape(c.groups, B)):
        x, y = s.rounded[g].max(0)
        groups.append(dict(**select, batch=j, x=x, y=y, members=code(g)))
    raw = [dict(**select, thresholds=code(key), multiplier=bid) for key, bid in bids]
    print(head["stage"], head["format"], s.t, low, high, len(raw), flush=True)
    return r, groups, raw, order


def main(checking, source=True):
    check_seals(
        "TEAK-CORE", "TEAK-PLAN", "TEAK-CODE", "SEQUOIA-CORE", "SEQUOIA-CODE", "SEQUOIA-COUNTS"
    )
    if checking:
        check_seals("TEAK-COUNTS")
    data = {name: receipt("teak_" + name) for name in SHAPES} if checking else {}
    new = defaultdict(list)
    for stage in ("check", "tune"):
        previous = pick(receipt("sequoia_summary"), stage=stage, align=A, batch=B, rate=F)
        check(len(previous) == 2)
        if source:
            counts, sign = ledger(stage)
            v = counts[F]
            check(all(r["positions"] == sign[F] for r in previous))
        else:
            check(checking)
            v = np.array(
                [
                    [int(r[k]) for k in ("input", "early", "late")]
                    for r in pick(data["shapes"], stage=stage)
                ],
                dtype=np.int64,
            )
        check(v.shape == (N, 3) and np.all(v[:, 2] > 0) and np.all(np.diff(v, axis=1) <= 0))
        for i, (x, y, z) in enumerate(v):
            new["shapes"].append(dict(stage=stage, item=i, input=x, early=y, late=z))
        base = np.argsort(v[:, 0], kind="stable")
        for flat in (False, True):
            head = dict(stage=stage, format="flat" if flat else "rectangle")
            (old,) = pick(previous, **head)
            ref, ideal = full(v, flat, A, B)
            low = high = repair = 0
            h = sha256()
            for s in profiles(v, flat, A):
                r, g, b, order = stage_solution(s, base, head, flat, data, checking)
                h.update(order.astype("<u4").tobytes())
                new["stages"].append(r)
                new["groups"].extend(g)
                new["bids"].extend(b)
                low += r["lower"]
                high += r["upper"]
                repair += r["repair"]
            check(
                ref == int(old["full"])
                and ideal == int(old["full_ideal"])
                and repair == int(old["repair"])
            )
            summary = dict(
                **head,
                n=N,
                full=ref,
                ideal=ideal,
                prior=int(old["lower"]),
                earlier=repair,
                lower=low,
                upper=high,
                best_lower=max(low, int(old["lower"])),
                min_fraction=low / ref,
                max_fraction=high / ref,
                gap=high / low - 1,
                margin=ref // 2 - high,
                strict=int(2 * high < ref),
                unrounded=high / ideal,
                order=h.hexdigest(),
            )
            new["summary"].append(summary)
            print("joint", stage, flat, low / ref, high / ref, high / ideal, flush=True)
    for key in SHAPES:
        if checking:
            check(data[key] == list(map(text, new[key])))
        else:
            write("teak_" + key, new[key])
        print(key, len(new[key]), flush=True)


if __name__ == "__main__":
    main(*{"export": (False, True), "verify": (True, True), "public": (True, False)}[sys.argv[1]])
