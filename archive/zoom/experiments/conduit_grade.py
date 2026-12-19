"""Grade only after verifying all mixed queue receipts. Keep source positions and text private."""

from collections import defaultdict

import numpy as np

from src.beacon import full_fees, require
from src.beacon_field import POWERS, SIZE
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_record import digest
from src.beacon_stats import QUALITY, draws
from src.capacity_audit import action
from src.conduit_grade import attribution, event_data, substitutions
from src.conduit_policy import CURRENT, FREE, MAIN, RANK, RETURN, TRIALS, VIEWS, returned
from src.data import OUT, squad
from src.dividend import LABELS
from src.dividend_bench import column
from src.dividend_grade import calibration, replace_quote
from src.fusion import Decision
from src.rescue_grade import breakdown
from src.velocity_store import check_seals
from src.verdict_policy import COLLECTIONS, PANELS, Answer

from .common import write
from .conduit_data import observations
from .conduit_service import path
from .nearby_stream import questions
from .observation_log import archive
from .pledge_service import context
from .reader_replay import records
from .recovery_panels import read
from .verdict_grade import labels


def verify():
    ready = {}
    queries = questions()
    for row, receipt in zip(records("conduit_service"), records("conduit_audit"), strict=True):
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
        obs = observations(panel, y)
        n = len(raw)
        require(
            np.array_equal(obs.pointer, t["pointer"])
            and t["forecasts"].shape == (len(VIEWS), len(LABELS), n),
            "Different opening",
        )
        items = {}
        costs = full_fees(y)
        for k, name in enumerate(CURRENT):
            mask = t["mask"][k]
            act = Decision(mask, t["trace"][k], (costs * ((mask[:, None] & POWERS) > 0)).sum(1))
            answer = Answer(act, t["code"][k]).checked(y)
            if name != FREE:
                order, codes, budget = event_data(events, name)
                depth = np.bincount(order[: n * budget // 16] // 8, minlength=n)
                oracle = action(events["path"], depth, costs)
                code = codes[np.arange(n), depth]
                require(
                    np.array_equal(oracle.trace, act.trace) and np.array_equal(code, answer.code),
                    "Different queue cut",
                )
            require(
                (name != FREE or not mask.any())
                and np.array_equal(answer.code[mask == 0], 2 * obs.pointer[mask == 0]),
                "Wrong proposal",
            )
            items[name] = answer
        require(
            np.array_equal(items[MAIN].code, items[RANK].code), "Different controlled alternative"
        )
        ready[panel] = y, raw, view, obs, items, t["forecasts"], events
        print("verified", panel, flush=True)
    require(tuple(ready) == tuple(PANELS), "Missing receipts")
    return ready


def assess(pending):
    prior = iter(read())
    rows, counts, paths, stats, ready = defaultdict(list), [], [], [], {}
    exact, moves = [], []
    for panel, n in PANELS.items():
        y, raw, view, obs, items, forecasts, event = pending.pop(panel)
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
        j = obs.pointer
        packets = dict(
            exchange=obs.packet, equilibrium=view.quotes.access("equilibrium")(np.arange(n), j)
        )
        banks = {
            k: replace_quote(book, j, view.label(data, j, t), raw, original=panel in ORIGINAL)
            for k, t in packets.items()
        }
        for tag, z in zip(VIEWS, forecasts, strict=True):
            for result in calibration(banks["exchange"], j, dict(zip(LABELS, z, strict=True))):
                stats.append(dict(panel=panel, view=tag, **result))
        old, new = items[RETURN], items[MAIN]
        moves.extend(
            dict(panel=panel, **t)
            for t in substitutions(
                banks["equilibrium"],
                banks["exchange"],
                old.act.mask,
                new.act.mask,
                old.code,
                new.code,
            )
        )
        for key, a in items.items():
            scored = banks[returned(key)]
            value = scored.score(a.act.mask, a.code)
            require(np.array_equal(a.act.billed, value["tokens"]), "Changed cost")
            local = [dict(panel=panel, method=key, **t) for t in scored.by_article(value)]
            rows[key].extend(local)
            hist = np.bincount(SIZE[a.act.mask], minlength=9)
            counts.append(
                dict(panel=panel, method=key, **{f"buy{j}": int(v) for j, v in enumerate(hist)})
            )
            paths.extend(dict(panel=panel, **t) for t in breakdown(scored, {key: a}))
            if key == FREE:
                values = scored.columns(value)
                r = dict(
                    panel=panel, method=key, n=n, **dict(zip(QUALITY, values[1:], strict=True))
                )
                require(column(local, [r]) == values, "Inconsistent fixed score")
                exact.append(r)
        ready[panel] = banks, event, len(np.unique(idx))
        print("graded", panel, n, flush=True)
        del book, view, raw, items, obs
    archive("conduit", rows)
    for name, p in (
        ("counts", counts),
        ("paths", paths),
        ("calibration", stats),
        ("exact", exact),
        ("moves", moves),
    ):
        write("conduit_" + name, p)
    return ready


def resample(ready):
    output = {}
    for section, parts in COLLECTIONS.items():
        sizes = [ready[p][2] for p in parts]
        weights = draws(sizes)
        adjustments = np.zeros((len(TRIALS), len(weights), 5))
        lo = 0
        for p, m in zip(parts, sizes, strict=True):
            banks, event, _ = ready[p]
            w = weights[:, lo : lo + m]
            for k, name in enumerate(TRIALS):
                adjustments[k] += attribution(banks[returned(name)], event, name, w)
            lo += m
        output[section] = adjustments
        print("reallocated", section, len(weights) - 1, len(TRIALS), flush=True)
    f = OUT / "conduit-shifts.npz"
    np.savez_compressed(f, **output)
    with np.load(f) as t:
        require(all(np.array_equal(t[k], v) for k, v in output.items()), "Lost resample")
    print("bytes", f.stat().st_size)


def main():
    check_seals(
        "CONDUIT-PLAN",
        "CONDUIT-CODE",
        "CONDUIT-SERVICE",
        "CONDUIT-AUDIT",
        "CONDUIT-GRADE-CODE",
        "CAPACITY-GRADES",
        "FEATHER-QUOTE",
    )
    resample(assess(verify()))


if __name__ == "__main__":
    main()
