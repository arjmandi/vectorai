"""Verify every selective receipt first, then evaluate the frozen answers."""

from collections import defaultdict

import numpy as np

from src.beacon import full_fees, require
from src.beacon_field import POWERS, SIZE
from src.beacon_panel import development
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_record import digest
from src.data import squad
from src.dividend_grade import replace_quote
from src.fusion import Decision
from src.overtake_trial import changes
from src.pledge import ALWAYS, CONTROL, NAMES, Proposal
from src.velocity_store import check_seals
from src.verdict_grade import Answers
from src.verdict_policy import Answer

from .common import write
from .dividend_estimate import setup
from .dividend_service import signal
from .nearby_stream import questions
from .observation_log import archive
from .overtake_select import law
from .pledge_fit import HOME, schedule
from .pledge_service import SETS, context, forecasts, structure
from .reader_replay import records
from .recovery_panels import read
from .verdict_grade import labels


def verify():
    ready = {}
    queries, old, prices, prior = questions(), schedule(), forecasts(), law()
    logs = records("pledge_actions")
    for row in records("pledge_service"):
        panel = row["panel"]
        path = HOME / f"actions-{panel}.npz"
        y, raw, stamp, words, view = context(panel, queries)
        require(
            panel not in ready
            and row["action_sha"] == digest(path)
            and int(row["n"]) == SETS[panel]
            and all(row[k] == v for k, v in stamp.items()),
            "Unverified observation log",
        )
        with np.load(path) as a:
            rank = a["rank"]
            data = {k: a[k] for k in ("mask", "trace", "code", "observed")}
        zero, _ = structure(**data)
        base = setup(panel, words, y, prior, prices.models)
        offer = Proposal.make(base, old)
        plans = prices.plan(offer)[0]
        require(
            np.array_equal(rank, offer.j)
            and np.array_equal(data["observed"], np.stack(list(plans.values()))),
            "Different actions before observation",
        )
        reads = full_fees(y)
        items = {}
        batch = [r for r in logs if r["panel"] == panel]
        for k, r in enumerate(batch):
            key = NAMES[k]
            mask = data["mask"][k]
            billed = (reads * ((mask[:, None] & POWERS) > 0)).sum(1)
            ans = Answer(Decision(mask, data["trace"][k], billed), data["code"][k]).checked(y)
            endpoint = view.quotes.access("equilibrium")
            risk = offer.observe(base, endpoint, plans[key])
            endpoint.audit(rank, mask, ans.code)
            rec = signal(panel, key, ans, endpoint, float(r["seconds"]))
            rec.update(**changes(base, old.policy, ans))
            require(
                {x: str(z) for x, z in rec.items()} == r
                and np.array_equal(mask == 0, risk <= offer.threshold)
                and np.array_equal(mask == 0, zero & plans[key]),
                "Altered proposal or assessment input",
            )
            items[key] = ans
        require(tuple(items) == NAMES, "Lost selective policy")
        ready[panel] = y, raw, view, rank, items, plans
        print("verified", panel, len(items), flush=True)
    require(tuple(ready) == tuple(SETS), "Missing panel record")
    return ready


def main():
    check_seals(
        "PLEDGE-PLAN",
        "PLEDGE-FIT-CODE",
        "PLEDGE-FIT",
        "PLEDGE-SERVICE-CODE",
        "PLEDGE-SERVICE",
        "PLEDGE-GRADE-CODE",
        "DIVIDEND-GRADE-CODE",
    )
    pending = verify()
    prior = iter(read())
    rows, counts, design = defaultdict(list), [], []
    for panel, n in SETS.items():
        y, raw, view, j, items, plans = pending.pop(panel)
        if panel == "check":
            _, paid, quality, truth, article = development(panel)
            require(np.array_equal(raw, paid), "Different design responses")
            book = Answers.make(y, raw, quality, truth, article)
        else:
            book = labels(panel, y, raw)
        if panel in ORIGINAL:
            tag, data = next(prior)
            require(tag == panel, "Unexpected order")
        else:
            data = squad(panel)
        require(
            n == book.n
            and np.array_equal(
                np.unique(data.cluster[view.rows], return_inverse=True)[1],
                np.unique(book.article, return_inverse=True)[1],
            )
            and np.array_equal(book.truth[:, ::2], view.ids == data.labels[view.rows, None]),
            "Different assessment questions",
        )
        packet = view.quotes.access("equilibrium")(np.arange(n), j)
        scored = replace_quote(
            book, j, view.label(data, j, packet), raw, original=panel in ORIGINAL
        )
        zero = items[CONTROL].act.mask == 0
        all_reads = SIZE[items[ALWAYS].act.mask]
        _, idx = np.unique(book.article, return_inverse=True)
        for key, ans in items.items():
            value = scored.score(ans.act.mask, ans.code)
            charge = plans[key]
            require(
                np.array_equal(ans.act.billed, value["tokens"])
                and np.array_equal(value["reads"], np.where(zero & charge, 0, all_reads)),
                "Different cost after grading",
            )
            if panel == "check":
                stats = scored.table(ans.act.mask[None], ans.code[None])
                design.append(
                    dict(
                        method=key,
                        n=n,
                        calls=int(charge.sum()),
                        **{k: arr[0] for k, arr in stats.items()},
                    )
                )
                continue
            histogram = np.bincount(SIZE[ans.act.mask], minlength=9)
            counts.append(
                dict(
                    panel=panel, method=key, **{f"buy{i}": int(v) for i, v in enumerate(histogram)}
                )
            )
            total = np.bincount(idx, charge.astype(float))
            rows[key].extend(
                dict(panel=panel, method=key, proposals=int(total[r["article"]]), **r)
                for r in scored.by_article(value)
            )
        print("graded", panel, n, flush=True)
    require(tuple(rows) == NAMES, "Missing assessment grades")
    archive("pledge", rows)
    write("pledge_counts", counts)
    write("pledge_design", design)


if __name__ == "__main__":
    main()
