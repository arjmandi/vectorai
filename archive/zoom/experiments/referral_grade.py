"""Replay selected specialists only after validating the frozen request orders."""

from csv import DictReader

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.enumeration import canonical, fingerprint, intervals, records
from src.enumeration_addresses import Surface, load, unpack
from src.referral import BUDGETS, LEVELS, MAIN, METHODS, PRIMARY, allocation
from src.referral_grade import blend, edits, frontier, inspect, paired, probabilities, score
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source
from .referral_fit import FILE, inventory, seals


def choices(index, n):
    verify("REFERRAL-ORDERS.sha256")
    with (RESULTS / "referral_choices.csv").open() as f:
        (row,) = list(DictReader(f))
    if digest(FILE) != row["sha256"] or int(row["n"]) != n:
        raise ValueError("Check saved ranks")
    with np.load(FILE, allow_pickle=False) as t:
        if index != str(t["index"]):
            raise ValueError("Reordered inputs")
        orders = {k: t[k] for k in METHODS}
        tokens = t["tokens"]
        selected = unpack(t["ptr"], t["addresses"], n)
    for p in orders.values():
        probabilities(n, p, 0)
    if tokens.shape != (n,) or min(tokens) < 1 or tokens.sum() != 531355:
        raise ValueError("Wrong small reader input counts")
    return orders, tokens, selected


def requests():
    seals()
    check_source("MultiSpanQA_data.zip")
    inputs = list(records("valid", labeled=False))
    index = inventory(inputs)
    n = len(inputs)
    orders, tokens, selected = choices(index, n)
    verify("DIAGONAL-REPLIES.sha256")
    base = load(RESULTS / "enumeration_replies.npz", index, n)
    large = load(RESULTS / "diagonal_replies.npz", index, n)
    suffixes = ("_strict", "", "_wide")
    for suffix in suffixes:
        if large["paper" + suffix] != large["paper_factor" + suffix]:
            raise ValueError("Different fast output")
    local = list(zip(*(base["ends_any" + s] for s in suffixes), strict=True))
    paid = list(zip(*(large["paper" + s] for s in suffixes), strict=True))
    surfaces = [Surface.from_request(x.x) for x in inputs]
    if any(
        surface.names(a) != surface.names(b[1])
        for surface, a, b in zip(surfaces, selected, local, strict=True)
    ):
        raise ArithmeticError("Local reader changed")
    with (RESULTS / "diagonal_validate.csv").open() as f:
        pairs = [
            (int(r["case"]), int(r["input"]))
            for r in DictReader(f)
            if (r["config"], r["role"], r["level"]) == ("paper", "dense", "center")
        ]
    ids, extra = map(np.asarray, zip(*pairs, strict=True))
    if not np.array_equal(ids, np.arange(n)) or extra.sum() != 492730 or min(extra) < 1:
        raise ValueError("Specialist charges do not agree")
    return inputs, surfaces, orders, local, paid, tokens, extra


def truth(inputs):
    data = list(records("valid"))
    smaller = {v.key: v for v in records("valid", expanded=False)}
    train = {fingerprint(r.x.words) for r in records("train", labeled=False)}
    groups = np.array([fingerprint(r.x.words) for r in data])
    if len(set(groups)) != 1941 or len(data) != 1959 or len(smaller) != 653:
        raise ValueError("Validation panel mismatch")
    multi = np.array([r.key in smaller for r in data])
    unseen = np.array([key not in train for key in groups])
    gold = []
    for r, e in zip(data, inputs, strict=True):
        if r.x != e.x or r.key != e.key or (r.key in smaller and smaller[r.key] != r):
            raise ValueError("Input or key mismatch")
        gold.append(canonical(r.x, intervals(r.tags)))
    sizes = np.array([len(g) for g in gold])
    if (
        tuple(np.bincount(np.minimum(sizes, 2))) != (653, 653, 653)
        or not np.array_equal(multi, sizes >= 2)
        or unseen.sum() != 1691
    ):
        raise ValueError("Unrecognized answer groups")
    views = dict(
        expanded=np.ones(len(data), bool),
        empty=sizes == 0,
        single=sizes == 1,
        multi=multi,
        unseen=unseen,
        multi_unseen=multi & unseen,
    )
    return gold, groups, views


def main():
    verify("REFERRAL-GRADE.sha256")
    data, surfaces, orders, local, specialist, first, second = requests()
    gold, groups, views = truth(data)
    mat, changes = inspect(surfaces, gold, local, specialist)
    n = len(data)
    main = allocation(n, PRIMARY)
    all_rules = {**orders, "random": None}
    plans = {k: probabilities(n, p, main) for k, p in all_rules.items()}
    audits = dict(all=views["expanded"], primary=plans["multiple"].astype(bool))
    write("referral_edits", list(edits(changes, audits)))
    rows = []
    for method, p in all_rules.items():
        for budget in BUDGETS:
            k = allocation(n, budget)
            pay = probabilities(n, p, k)
            for i, contract in enumerate(("replace", "retain"), 1):
                for v, level in enumerate(LEVELS):
                    for panel, keep in views.items():
                        if panel != "expanded" and budget not in (PRIMARY, BUDGETS[0], BUDGETS[-1]):
                            continue
                        if budget != PRIMARY and (v != 1 or i != 1) and method != "multiple":
                            continue
                        counts = score(
                            mat[0, v], mat[i, v], pay, keep, first, second, views["multi"]
                        )
                        rows.append(
                            dict(
                                method=method,
                                k=k,
                                contract=contract,
                                level=level,
                                panel=panel,
                                **counts,
                            )
                        )
    write("referral_panels", rows)
    a, b = mat[:2, 1, :, :3]
    if tuple(a.sum(0)) != (2052, 2889, 3217) or tuple(b.sum(0)) != (1996, 4021, 3217):
        raise ArithmeticError("Check central counts")
    candidates = {
        "local": a,
        "specialist": b,
        **{name: blend(a, b, w) for name, w in plans.items()},
    }
    pairs = paired(candidates["multiple"], {k: candidates[k] for k in MAIN}, groups)
    write("referral_pairs", pairs)
    print("primary", pairs[0]["primary"], "lower", min(r["low"] for r in pairs), flush=True)
    for role, other in (("replace", b), ("retain", mat[2, 1, :, :3])):
        cert, summary, grid = frontier(a.astype(np.int64), other.astype(np.int64), orders, main)
        write(f"referral_{role}_limit", [cert])
        write(f"referral_{role}_summary", summary)
        write(f"referral_{role}_curve", grid)
        print(role, cert, flush=True)


if __name__ == "__main__":
    main()
