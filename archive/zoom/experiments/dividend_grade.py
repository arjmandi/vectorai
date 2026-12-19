"""Verify every issued observation before grading an answer or comparing output costs."""

import json
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_stats import QUALITY
from src.data import squad
from src.dividend import address
from src.dividend_bench import column
from src.dividend_grade import replace_quote
from src.dividend_policy import OPENINGS, ZERO, plan
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .common import write
from .dividend_data import inputs
from .dividend_service import CONFIG, CURRENT, opening_for, restore
from .nearby_stream import questions, streams
from .observation_log import archive
from .reader_replay import records
from .recovery_panels import read
from .verdict_grade import labels
from .verdict_service import capture


def verified(plans):
    result = {}
    queries = questions()
    actions = records("dividend_actions")
    for row in records("dividend_service"):
        panel = row["panel"]
        y, raw, ids = capture(panel)
        view = inputs(panel, y, streams(panel, y, queries))
        entries, p, lead = restore(row, actions, y, ids, plans, view)
        result[panel] = y, raw, view, entries, p, lead
    require(tuple(result) == tuple(PANELS), "Missing action sequences")
    return result


def main():
    check_seals(
        "DIVIDEND-PLAN",
        "DIVIDEND-FIT-CODE",
        "DIVIDEND-DESIGN",
        "DIVIDEND-SELECT",
        "DIVIDEND-SERVICE-CODE",
        "DIVIDEND-SERVICE",
        "DIVIDEND-GRADE-CODE",
        "FEATHER-QUOTE",
    )
    plans = plan(json.loads(CONFIG.read_bytes()))
    pending = verified(plans)
    print("verified all issued requests", flush=True)
    prior = iter(read())
    rows = defaultdict(list)
    counts, exact = [], []
    for panel, n in PANELS.items():
        y, raw, view, items, p, lead = pending.pop(panel)
        book = labels(panel, y, raw)
        if panel in ORIGINAL:
            name, data = next(prior)
            require(name == panel, "Changed release order")
        else:
            data = squad(panel)
        require(
            n == book.n
            and np.array_equal(
                np.unique(data.cluster[view.rows], return_inverse=True)[1],
                np.unique(book.article, return_inverse=True)[1],
            )
            and np.array_equal(book.truth[:, ::2], view.ids == data.labels[view.rows, None]),
            "Changed references",
        )
        i = np.arange(n)
        banks = {}
        for q, site in OPENINGS:
            j = address(p, lead, site)
            packet = view.quotes.access(q)(i, j)
            scored = replace_quote(
                book, j, view.label(data, j, packet), raw, original=panel in ORIGINAL
            )
            if q == "main":
                require(
                    np.array_equal(scored.same, book.same)
                    and np.array_equal(scored.quality, book.quality),
                    "Original grades disagree",
                )
            banks[q, site] = scored
        for key, a in items.items():
            current = banks[opening_for(key, plans)]
            grade = current.score(a.act.mask, a.code)
            require(np.array_equal(a.act.billed, grade["tokens"]), "Changed verification cost")
            local = [dict(panel=panel, method=key, **t) for t in current.by_article(grade)]
            rows[key].extend(local)
            histogram = np.bincount(SIZE[a.act.mask], minlength=9)
            counts.append(
                dict(
                    panel=panel, method=key, **{f"buy{j}": int(v) for j, v in enumerate(histogram)}
                )
            )
            if key in ZERO:
                values = current.columns(grade)
                r = dict(
                    panel=panel, method=key, n=n, **dict(zip(QUALITY, values[1:], strict=True))
                )
                require(column(local, [r]) == values, "Inconsistent fixed score")
                exact.append(r)
        print(panel, len(items), book.n, flush=True)
        del banks, view, items, book
    require(tuple(rows) == CURRENT, "Missing answers")
    archive("dividend", rows)
    write("dividend_counts", counts)
    write("dividend_exact", exact)


if __name__ == "__main__":
    main()
