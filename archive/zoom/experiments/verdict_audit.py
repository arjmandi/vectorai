"""Replay complete disclosure paths only after committing actions and scores."""

import json
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import POWERS, SIZE
from src.opportunity_net import distribution
from src.trail import Access, history
from src.velocity_store import check_seals
from src.verdict import READOUTS, depth, play
from src.verdict_grade import replay
from src.verdict_policy import MATCH, PANELS, settings

from .beacon_select import frozen
from .common import write
from .reader_replay import records
from .value_read import models
from .verdict_grade import acquisitions, labels
from .verdict_select import PATH


def compare_path(ans, j, fee, key, rule):
    count = depth(j.price, key, [fee])
    mask, code = replay(j, count, READOUTS.index(rule))
    order = history(j.action.trace)
    expected = np.where(np.arange(8) < count[0, :, None], order, -1)
    require(
        np.array_equal(mask[0], ans.act.mask)
        and np.array_equal(code[0], ans.code)
        and np.array_equal(expected, history(ans.act.trace)),
        "Disclosed path differed",
    )
    return int(mask.size)


def numbers(panel, ans, j, fee):
    size = SIZE[ans.act.mask]
    prices = j.price
    best, second, upper, fixed = prices.transpose(2, 0, 1)
    seq = np.arange(8)
    seen = seq <= size[:, None]
    stop = seq == size[:, None]
    buy = seq < size[:, None]
    require(np.array_equal((second > fee) & seen, buy), "Wrong two step prices")
    changed = j.order[:, :, 0] != j.order[:, :, 1]
    require(np.min(np.diff(prices, axis=2)) >= -1e-10, "Out-of-order prices")
    for k in (-1, *range(8)):
        here = np.ones_like(seen, bool) if k < 0 else np.broadcast_to(seq == k, seen.shape)
        visited = seen & here
        paid = buy & here
        last = stop & here

        def count(mask, here=here):
            return int((mask & here).sum())

        yield dict(
            panel=panel,
            depth=k,
            n=len(size),
            visits=count(visited),
            buys=count(paid),
            stops=count(last),
            exhausted=int((size == 8).sum()) if k == -1 else 0,
            immediate=count(paid & (best > fee)),
            option=count(paid & (best <= fee)),
            different=count(paid & changed),
            different_gain=count(paid & changed & (second - best > 1e-11)),
            changed_initial=count(paid & changed & (seq == 0)),
            certified=count(last & (upper <= fee)),
            permanent=count(last & (fixed <= fee)),
            all_decisions=count(here),
            all_ambiguous=count((second <= fee) & (upper > fee)),
            all_past=count((second <= fee) & (fixed > fee)),
            all_changed=count(changed),
            all_gain=count(second - best > 1e-11),
            evaluations=int(j.probes[here].sum()),
            max_evaluations=int(j.probes[here].max()),
            max_gap=float(j.gap[here].max()),
            order_violation=max(0.0, -float(np.diff(prices, axis=2)[here].min())),
            sum_gap=float((upper - second)[visited].sum()),
            previous_gap=float((fixed - second)[visited].sum()),
        )


def outcome(panel, book, y, raw, acts):
    main = acts[MATCH]
    code = main.code
    n = len(code)
    i = np.arange(n)
    rank = code // 2
    seen = (main.act.mask & POWERS[rank]) > 0
    use = (code % 2) == 1
    same = (raw[i, rank, 0] == y["starts"][i, rank]) & (raw[i, rank, 1] == y["ends"][i, rank])
    changed = main.code != acts["same_plain"].code
    full = 2 * book.winner + 1
    f = book.quality[i, code]
    hit = book.truth[i, code]
    rival = book.quality[i, acts["same_fixed"].code]
    simple = book.quality[i, acts["same_plain"].code]
    possible = book.quality.max(1)
    supported = (book.truth * book.quality).max(1)
    modes = {
        "unread": ~seen,
        "old_same": seen & ~use & same,
        "old_changed": seen & ~use & ~same,
        "new_same": use & same,
        "new_changed": use & ~same,
    }
    require(np.all(sum(modes.values()) == 1), "Wrong return types")
    for key, group in {
        "all": np.ones(n, bool),
        "missing": ~book.truth.any(1),
        "late": book.flags[:, 2],
        "hard": book.flags[:, 3],
    }.items():
        for label, flag in dict(**modes, changed_by_weight=changed, any=np.ones(n, bool)).items():
            mask = group & flag

            def add(a, mask=mask):
                return a[mask].sum().item()

            yield dict(
                panel=panel,
                group=key,
                kind=label,
                n=int(mask.sum()),
                reads=add(SIZE[main.act.mask]),
                returned=add(f),
                source=add(hit),
                full=add(book.quality[i, full]),
                original_rule=add(rival),
                uniform=add(simple),
                better=add(f > rival),
                worse=add(f < rival),
                available=add(possible),
                supported=add(supported),
            )


def main():
    check_seals("VERDICT-GRADE", "VERDICT-SELECT", "VERDICT-SERVICE", "VERDICT-AUDIT-CODE")
    plan = settings(json.loads(PATH.read_text()))
    requests = acquisitions(records("verdict_actions"))
    networks = models("8-4694")
    base = frozen()
    paths = defaultdict(list)
    for k, r in plan.items():
        key, rule, m, p = r.components
        if not r.fallback:
            paths[r.u, r.v, m, p, key == "one"].append(k)
    audits = []
    groups = []
    for panel, (y, raw, acts) in requests.items():
        law = distribution(networks, y, 8).verify()
        est = base(y)
        rows = 0
        for (_, _, _, _, one), keys in paths.items():
            model = plan[keys[0]].model(y, law, est)
            gate = Access(raw)
            j = play(
                y,
                model,
                gate,
                "one" if one else "two",
                count=8,
                audit=any(
                    plan[k].components[0] in ("upper", "permanent", "mid") or k == MATCH
                    for k in keys
                ),
            )
            gate.match(j.action)
            for k in keys:
                r = plan[k]
                rows += compare_path(acts[k], j, r.fee, *r.components[:2])
                if k == MATCH:
                    audits.extend(numbers(panel, acts[k], j, r.fee))
        skipped = 0
        for k, r in plan.items():
            if r.fallback:
                for a, b in [
                    (acts[k].act.trace, acts["retrieval_8"].act.trace),
                    (acts[k].code, acts["retrieval_8"].code),
                ]:
                    require(np.array_equal(a, b), "Incorrect fallback")
                skipped += len(raw)
        book = labels(panel, y, raw)
        groups.extend(outcome(panel, book, y, raw, acts))
        require(rows + skipped == len(plan) * PANELS[panel], "Incomplete replay")
        print(panel, len(paths), rows, skipped, flush=True)
    write("verdict_numerics", audits)
    write("verdict_returns", groups)


if __name__ == "__main__":
    main()
