"""Verify every record of acquisition before computing the grades."""

from collections import defaultdict

import numpy as np

from src.accord import CONTROL, FIXED, NAMES, PLANS
from src.accord_fixed import columns, encode
from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_stats import METRICS
from src.data import OUT, squad
from src.dividend import separate
from src.dividend_grade import replace_quote
from src.dividend_policy import PRIMARY as PREVIOUS
from src.overtake import FEES
from src.rank_forecast import opening
from src.tilt import weights
from src.velocity_store import check_seals
from src.verdict_policy import PANELS

from .accord_service import path_for, restore
from .common import write
from .nearby_stream import questions
from .observation_log import archive
from .pledge_service import context
from .reader_replay import load, records
from .recovery_panels import read
from .verdict_grade import labels

TABLE = OUT / "accord-totals.npz"


def verify():
    ready = {}
    queries = questions()
    logs = records("accord_actions")
    for row in records("accord_service"):
        panel = row["panel"]
        y, raw, ids, _, view = context(panel, queries)
        items, j = restore(row, logs, y, ids, view)
        with np.load(path_for(panel)) as f:
            away = separate(f["p"], weights(opening(y), 2, 8), j)[0]
        ready[panel] = y, raw, view, items, j, away
        print("verified", panel, len(items), flush=True)
    require(tuple(ready) == tuple(PANELS), "Incomplete receipts")
    return ready


def main():
    check_seals(
        "ACCORD-PLAN",
        "ACCORD-SERVICE-CODE",
        "ACCORD-SERVICE",
        "ACCORD-GRADE-CODE",
        "DIVIDEND-GRADE-CODE",
        "DIVIDEND-GRADES",
        "FEATHER-QUOTE",
    )
    pending = verify()
    prior = iter(read())
    rows, counts, stats = defaultdict(list), [], {}
    for panel, n in PANELS.items():
        y, raw, view, items, j, away = pending.pop(panel)
        book = labels(panel, y, raw)
        if panel in ORIGINAL:
            name, data = next(prior)
            require(name == panel, "Assessment order")
        else:
            data = squad(panel)
        idx = np.unique(book.article, return_inverse=True)[1]
        require(
            n == book.n
            and np.array_equal(np.unique(data.cluster[view.rows], return_inverse=True)[1], idx)
            and np.array_equal(book.truth[:, ::2], view.ids == data.labels[view.rows, None]),
            "Assessment pairing changed",
        )
        packet = view.quotes.access("equilibrium")(np.arange(n), j)
        scored = replace_quote(
            book, j, view.label(data, j, packet), raw, original=panel in ORIGINAL
        )
        for key, plan in PLANS.items():
            ans = items[key]
            value = scored.score(ans.act.mask, ans.code)
            charged = plan.eta * away <= FEES[plan.start]
            require(
                np.array_equal(ans.act.billed, value["tokens"])
                and (charged | (value["reads"] > 0)).all(),
                "Changed bills",
            )
            histogram = np.bincount(SIZE[ans.act.mask], minlength=9)
            counts.append(
                dict(
                    panel=panel, method=key, **{f"buy{i}": int(v) for i, v in enumerate(histogram)}
                )
            )
            total = np.bincount(idx, charged.astype(float))
            rows[key].extend(
                dict(panel=panel, method=key, proposals=int(total[r["article"]]), **r)
                for r in scored.by_article(value)
            )
        # Control actions never use the new quotation. Include the two original reference columns.
        denom, sums = encode(book, y, items)
        stats[panel + "_counts"] = denom
        stats[panel + "_table"] = sums
        for k, x in enumerate(columns(denom, sums)):
            if k % 29 == 0:
                a = items[tuple(FIXED)[k]]
                require(book.columns(book.score(a.act.mask, a.code)) == x, "Changed exact totals")
        print("graded", panel, len(items), len(denom), flush=True)
        del book, scored, items, view
    require(tuple(rows) == NAMES, "Missing grade")
    for a, b in zip(rows[CONTROL], load("dividend")[PREVIOUS], strict=True):
        require(
            all(a[t] == b[t] for t in ("panel", "article", "n", "n_late", "n_hard", *METRICS)),
            "Prior grades changed",
        )
    archive("accord", rows)
    write("accord_counts", counts)
    np.savez_compressed(TABLE, **stats)
    with np.load(TABLE) as f:
        require(all(np.array_equal(f[k], v) for k, v in stats.items()), "Lost fixed scores")


if __name__ == "__main__":
    main()
