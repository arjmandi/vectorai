"""Verify the live service against every earlier GPU request and recompute paired comparisons."""

from collections import defaultdict

import numpy as np

from src.clerk import PASSES, methods, sequence
from src.enumeration_addresses import Surface
from src.enumeration_metrics import measure, paired, stats
from src.graft import work
from src.pupil_data import queries
from src.relay_service import storage
from src.rungs_signals import order
from src.tally_choice import LEVELS
from src.tally_grade import expansion
from src.vertex_study import verify

from . import clerk_read
from .clerk_grade import BASE, SEED, changes, load, summarize
from .clerk_read import config
from .common import write
from .referral_grade import truth


def tasks(file):
    rows = config(file)
    if [(int(r["rep"]), int(r["position"]), r["mode"]) for r in rows] != list(sequence()):
        raise ArithmeticError("Unexpected job order")
    return rows


def review():
    for label in ("CODE", "PILOT", "PLAN", "TIME"):
        verify(f"RELAY-SERVICE-{label}.sha256")
    for label in ("TIME", "GRADE-CODE", "CHECK", "CODE", "RESULTS"):
        verify(f"CLERK-{label}.sha256")
    data = queries("valid")
    rank = order(data)
    bill = np.asarray([work(r.x) for r in data], np.int64)
    gold, group, masks = truth(data)
    pages = [Surface.from_request(r.x) for r in data]
    cost = int(bill[:, 1].sum())
    reports = {k: [] for k in methods()}
    values = {k: [] for k in methods()}
    first = {}
    compare = []
    scores = []
    zoom = []
    original = tasks("clerk_time")
    current = tasks("relay_live_time")
    for old, row in zip(original, current, strict=True):
        name = row["mode"]
        rep = int(row["rep"])
        base = load(old, data, rank, bill)
        with storage(clerk_read):
            ans, used = load(row, data, rank, bill)
        if rep == 1:
            first[name] = (ans, used)
        for tag, ref in (("rep1", first[name]), ("clerk", base)):
            compare.append(
                dict(mode=name, rep=rep, reference=tag, **changes(pages, ref, (ans, used)))
            )
        reports[name].append(row)
        for k in LEVELS:
            v = np.array([measure(s, g, y) for s, g, y in zip(pages, gold, ans[k], strict=True)])
            for region, mask in masks.items():
                scores.append(dict(mode=name, rep=rep, level=k, scope=region, **stats(v[mask])))
            if k == "center":
                values[name].append(v)
        for a, b in zip(LEVELS[:-1], LEVELS[1:], strict=True):
            diff = expansion(pages, gold, ans[a], ans[b])
            if diff["unstable"]:
                raise ArithmeticError("Changed quotation")
            zoom.append(dict(mode=name, rep=rep, a=a, b=b, **diff))
    if any(len(v) != len(PASSES) for v in values.values()):
        raise ValueError("Missing repetition")
    effects = [
        dict(
            mode=k,
            reference=BASE,
            **paired(v[0], values[BASE][0], group, family=len(values) - 1, seed=SEED),
        )
        for k, v in values.items()
        if k != BASE
    ]
    out = summarize(reports, values, cost, effects)
    previous = {v["mode"]: v for v in config("clerk_summary")}
    delta = defaultdict(int)
    for result in compare:
        delta[result["mode"]] += int(result["buys"]) + sum(
            int(result[level + "_spans"]) for level in LEVELS
        )
    for current in out:
        k = current["mode"]
        ref = previous[k]
        if delta[k] == 0 and abs(float(ref["em_f1"]) - current["em_f1"]) > 1e-10:
            raise ArithmeticError("Unchanged answers have different grades")
        for field in ("decision", "total", "wall", "em_f1"):
            current["old_" + field] = float(ref[field])
        current["ratio"] = current["old_total"] / current["total"]
    for stem, items in (
        ("scores", scores),
        ("effects", effects),
        ("changes", compare),
        ("zoom", zoom),
        ("summary", out),
    ):
        write("relay_live_" + stem, items)
    print("verified", len(reports), len(scores), "changes", sum(delta.values()), flush=True)


if __name__ == "__main__":
    review()
