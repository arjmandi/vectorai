"""Attach answer quality after both allocation checks, then replan inside article draws."""

from collections import defaultdict

import numpy as np

from src.beacon import full_fees, require
from src.beacon_field import POWERS, SIZE
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_record import digest
from src.beacon_stats import draws
from src.capacity import CONTROL, MAIN, NAMES, ROUTES, STUDIES, TRIALS, VOTES, Batches
from src.capacity_audit import action
from src.capacity_grade import attribution, encode
from src.data import OUT, squad
from src.dividend_grade import replace_quote
from src.fusion import Decision
from src.rescue_grade import breakdown
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS, Answer

from .capacity_service import path
from .common import write
from .nearby_stream import questions
from .observation_log import archive
from .pledge_service import context
from .reader_replay import records
from .recovery_panels import read
from .verdict_grade import labels


def verify():
    ready = {}
    queries = questions()
    for row, receipt in zip(records("capacity_service"), records("capacity_audit"), strict=True):
        panel = row["panel"]
        a, b = path(panel), path(panel, "events")
        y, raw, ids, _, view = context(panel, queries)
        require(
            receipt["panel"] == panel
            and all(row[k] == v for k, v in ids.items())
            and digest(a) == row["action_sha"]
            and digest(b) == receipt["sha"],
            "Unverified allocations",
        )
        with np.load(a) as f, np.load(b) as g:
            t, events = dict(f), dict(g)
        items = {}
        costs = full_fees(y)
        for k, name in enumerate(NAMES):
            mask = t["mask"][k]
            act = Decision(mask, t["trace"][k], (costs * ((mask[:, None] & POWERS) > 0)).sum(1))
            answer = Answer(act, t["code"][k]).checked(y)
            run, vote = TRIALS[name]
            route, budget, width = STUDIES[run]
            batches = Batches.make(len(raw), budget, width)
            batches.verify(mask)
            if not width:
                order = events["order"][tuple(ROUTES).index(route)]
                depth = np.bincount(order[: batches.limits[0]] // 8, minlength=len(raw))
                oracle = action(events["path"], depth, costs)
                code = events["code"][VOTES.index(vote), np.arange(len(raw)), depth]
                require(
                    np.array_equal(oracle.trace, act.trace) and np.array_equal(code, answer.code),
                    "Different resampling baseline",
                )
            items[name] = answer
        require(t["fixed"].shape == (len(CONTROL), len(raw)), "Lost controls")
        ready[panel] = y, raw, view, t["pointer"], items, t["fixed"], events
        print("verified", panel, flush=True)
    require(tuple(ready) == tuple(PANELS), "Missing receipts")
    return ready


def assess(pending):
    prior = iter(read())
    rows, counts, paths, stats, ready = defaultdict(list), [], [], {}, {}
    for panel, n in PANELS.items():
        y, raw, view, j, items, codes, event = pending.pop(panel)
        book = labels(panel, y, raw)
        if panel in ORIGINAL:
            name, data = next(prior)
            require(name == panel, "Unexpected order")
        else:
            data = squad(panel)
        idx = np.unique(book.article, return_inverse=True)[1]
        require(
            n == book.n
            and np.array_equal(idx, np.unique(data.cluster[view.rows], return_inverse=True)[1])
            and np.array_equal(book.truth[:, ::2], view.ids == data.labels[view.rows, None]),
            "Mismatched questions",
        )
        packet = view.quotes.access("equilibrium")(np.arange(n), j)
        scored = replace_quote(
            book, j, view.label(data, j, packet), raw, original=panel in ORIGINAL
        )
        for key, a in items.items():
            value = scored.score(a.act.mask, a.code)
            require(np.array_equal(a.act.billed, value["tokens"]), "Changed cost")
            rows[key].extend(dict(panel=panel, method=key, **t) for t in scored.by_article(value))
            hist = np.bincount(SIZE[a.act.mask], minlength=9)
            counts.append(
                dict(panel=panel, method=key, **{f"buy{j}": int(v) for j, v in enumerate(hist)})
            )
        paths.extend(dict(panel=panel, **t) for t in breakdown(scored, items))
        denom, t = encode(book, y, codes)
        stats[panel + "_counts"] = denom
        stats[panel + "_table"] = t
        ready[panel] = scored, event, len(denom)
        print("graded", panel, n, len(denom), flush=True)
        del book, view, raw, items, codes
    archive("capacity", rows)
    write("capacity_counts", counts)
    write("capacity_paths", paths)
    np.savez_compressed(OUT / "capacity-totals.npz", **stats)
    return ready


def resample(ready):
    output = {}
    for section, parts in COLLECTIONS.items():
        sizes = [ready[p][2] for p in parts]
        weights = draws(sizes)
        adjustments = np.zeros((len(MAIN), len(weights), 5))
        lo = 0
        for p, m in zip(parts, sizes, strict=True):
            book, event, _ = ready[p]
            w = weights[:, lo : lo + m]
            for k, name in enumerate(MAIN):
                adjustments[k] += attribution(book, event, name, w)
            lo += m
        # The public archive contains only changes in aggregate totals for each draw.
        output[section] = adjustments
        print("reallocated", section, len(weights) - 1, len(MAIN), flush=True)
    f = OUT / "capacity-shifts.npz"
    np.savez_compressed(f, **output)
    with np.load(f) as t:
        require(all(np.array_equal(t[k], v) for k, v in output.items()), "Lost resample")
    print("bytes", f.stat().st_size)


def main():
    check_seals(
        "CAPACITY-PLAN",
        "CAPACITY-CODE",
        "CAPACITY-SERVICE",
        "CAPACITY-AUDIT",
        "CAPACITY-GRADE-CODE",
        "ACCORD-GRADES",
        "FEATHER-QUOTE",
    )
    resample(assess(verify()))


if __name__ == "__main__":
    main()
