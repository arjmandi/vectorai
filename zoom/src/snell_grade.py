"""Independent paid service records and price scores for complete recorded paths."""

from time import perf_counter

import numpy as np

from .beacon_field import PRICES
from .fusion_grade import receipts
from .snell import curve, hindsight, integrated, require, tails
from .snell_data import OUTCOMES, PREMIUM, Grades
from .snell_policy import PRIMARY, execute, offline, select

REFERENCES = {
    "fusion": ("policy_winner_sum_paid_direct", "winner_sum_split_target"),
    "chime": ("fixed_winner_full_direct", "source_now_paid_target", "source_weight_paid_target"),
    "lantern": ("source_score_target",),
}
BASES = ("retrieval_0", "retrieval_1", "locator_1", "learned_1", "locator_8")


def queue(rules, primary=PRIMARY, refs=REFERENCES):
    require(primary in rules, "No primary method")
    out = [
        primary,
        *(k for k in rules if k != primary),
        *(k for v in refs.values() for k in v),
        *BASES,
    ]
    require(len(out) == len(set(out)), "Method name collision")
    return out


def commit(panel, view, raw, models, rules, execute_rule=execute):
    actions = {}
    log = []
    for key, g in rules.items():
        before = perf_counter()
        act, attempts = execute_rule(view, raw, models, g)
        info = receipts(panel, key, act, perf_counter() - before)
        hist = np.bincount(act.mask, minlength=256)
        require(hist.sum() == len(raw), "Missing decision")
        expected = (
            0
            if g.fixed != -1
            else len(raw) - int(g.start < 0) * len(raw) + info["reads"] - hist[255]
        )
        require(expected == attempts, "Missing price evaluation")
        log.append(dict(**info, attempts=int(attempts), fixed=g.fixed))
        actions[key] = act.mask, act.billed
    return actions, log


def score(panel, key, level, d, rule, p, z, baseline, upper, prices=PRICES):
    thresholds = tails(z)
    area = integrated(d, thresholds)
    require(np.max(area - upper) < 1e-8, "Claimed more gain than hindsight")
    reads, net = curve(d, thresholds, prices)
    require(np.max(net - p) < 1e-8 and np.all(np.diff(reads) <= 0), "Price check failed")
    late, hard = PREMIUM[level]
    row = dict(panel=panel, outcome=key, level=level, late=late, hard=hard, rule=rule, n=len(d))
    notes = dict(
        **row,
        free=float(baseline),
        area=area.mean(),
        ceiling=upper.mean(),
        gap=(upper - area).mean(),
        at_zero=reads[0],
        wins=int((area > 0).sum()),
        misses=int((area < 0).sum()),
        first_stop=int((z[:, 0] == 0).sum()),
    )
    observations = [
        dict(**row, price=price, reads=a, net=b, ceiling=c)
        for price, a, b, c in zip(prices, reads, net, p, strict=True)
    ]
    return notes, observations


def comparisons(view, ledger, predictions, primary_names=OUTCOMES):
    d = Grades.from_ledger(view, ledger)
    for level in range(len(PREMIUM)):
        for name in primary_names:
            y = d.scores(name, level)
            methods = [mode + "_" + name for mode in ("option", "immediate", "terminal")]
            if name == "protect":
                methods += ["inside", "current", "remaining"]
            yield name, level, y, {k: predictions[k, level] for k in methods}


def frontier(panel, key, level, y, items):
    inc = np.diff(y, axis=1)
    oracle = hindsight(inc)
    upper = integrated(inc, oracle)
    ceiling = curve(inc, oracle, PRICES)[1]
    require("oracle" not in items, "Invalid comparison")
    for rule, z in (("oracle", oracle), *items.items()):
        yield score(panel, key, level, inc, rule, ceiling, z, y[:, 0].mean(), upper)


def confirm(panel, view, raw, ledger, models, rules, actions):
    x = view.replay(raw)
    predictions = {key: offline(x, models, key) for key in models}
    for key, g in rules.items():
        replay = select(view, predictions[g.model()], g)
        require(np.array_equal(actions[key][0], replay), "Paid actions changed on replay")
    for item in comparisons(view, ledger, predictions):
        yield from frontier(panel, *item)


def verify_receipts(rows, summaries, rules):
    known = {(r["method"], r["panel"]): r for r in summaries}
    seen = set()
    for r in rows:
        index = r["method"], r["panel"]
        q = known[index]
        g = rules[r["method"]]
        counts = [int(q[f"buy{j}"]) for j in range(9)]
        reads = sum(j * k for j, k in enumerate(counts))
        attempts = (
            0 if g.fixed != -1 else sum(counts) - int(g.start < 0) * sum(counts) + reads - counts[8]
        )
        require(
            index not in seen
            and reads == int(r["reads"])
            and sum(counts) == int(r["n"])
            and sum(counts[1:]) == int(r["paid"])
            and sum(counts[2:]) == int(r["first_two"])
            and sum(counts[3:]) == int(r["third"])
            and int(r["attempts"]) == attempts
            and int(r["fixed"]) == g.fixed
            and all(len(r[k]) == 64 for k in ("mask_sha", "order_sha"))
            and abs(float(q["tokens"]) * sum(counts) - int(r["tokens"])) < 1e-6,
            "Invalid service record",
        )
        seen.add(index)
    require(len(seen) == 3 * len(rules), "Missing comparison")
    return len(seen)


def verify_prices(area, prices):
    def index(r):
        return r["panel"], r["outcome"], r["level"], r["rule"]

    book = {index(r): r for r in area}
    require(
        len(book) == len(area) > 0 and len(prices) == len(area) * len(PRICES), "Missing price trace"
    )
    last = {}
    for r in prices:
        k = index(r)
        t, a, b = last.get(k, (0, 8.0, 1e9))
        x, y, c = map(float, (r["reads"], r["net"], r["ceiling"]))
        require(
            k in book
            and float(r["price"]) == PRICES[t]
            and 0 <= x <= a
            and y <= c + 1e-8
            and c <= b + 1e-8
            and (t > 0 or float(book[k]["at_zero"]) == x),
            "Invalid price curve",
        )
        last[k] = (t + 1, x, c)
    require(
        len(last) == len(book) and all(t == len(PRICES) for t, _, _ in last.values()),
        "Bad price count",
    )
    for r in area:
        val, upper, gap = map(float, (r["area"], r["ceiling"], r["gap"]))
        require(
            abs(val + gap - upper) < 1e-9
            and gap >= -1e-9
            and (r["rule"] != "oracle" or abs(gap) < 1e-9),
            "Incorrect area",
        )
    return len(prices) + len(area)
