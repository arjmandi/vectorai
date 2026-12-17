"""Give the fixed early-response menu a selector who already knows the answers."""

import csv
import sys
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from src.crest import combine, curve, dynamic, ensure, human, until_twice
from src.folio_handles import references
from src.folio_score import labels
from src.horizon_store import observed, read
from src.velocity_apply import QWEN, VOCAB, layer_bill
from src.velocity_fit import DEPTHS, PLANS, offers
from src.velocity_store import check_seals
from src.velocity_window import individual

from .horizon_replay import FOLDER, numbers, rows
from .velocity_select import load_models

EARLY = DEPTHS[0]
END = QWEN.layers
FAMILIES = (*PLANS, "union", "perfect")
N = 1552
NATIVE = 740660015202304
HARD = 873


def earliest(outcomes, last):
    ensure(
        outcomes.ndim == 2
        and outcomes.shape == (len(last), len(DEPTHS))
        and outcomes.dtype == bool
        and last.ndim == 1
        and last.dtype == bool
    )
    return np.minimum(
        np.where(outcomes, np.array(DEPTHS), END + 1).min(1), np.where(last, END, END + 1)
    )


def hypothetical(same, right, hits):
    return earliest(same, np.ones(len(hits), bool)), earliest(right, hits)


def validate(q, entry, targets, hard, methods, lookup):
    n = len(targets)
    teacher = q.final.argmax(1)
    hits = teacher == targets
    cost = list(map(int, layer_bill(q)))
    ensure(
        len(cost) == entry["n"] == n
        and sum(cost) * END + VOCAB * n == entry["mac"]
        and int(hits.sum()) == entry["correct"]
        and int(hits[hard].sum()) == entry["hard_correct"]
    )
    tests = []
    tie = []
    all_same = []
    all_right = []
    for f in PLANS:
        seq = offers(q, methods[f])
        each = individual(q, methods[f])
        same = seq.selected == teacher[:, None]
        right = seq.selected == targets[:, None]
        all_same.append(same)
        all_right.append(right)
        for j, d in enumerate(DEPTHS):
            item = lookup[q.number, f, d]
            diff = int((seq.selected[:, j] != each.selected[:, j]).sum())
            tie.append(diff)
            ensure(
                int(same[:, j].sum()) == item["same"]
                and int(right[:, j].sum()) == item["correct"]
                and int(right[hard, j].sum()) == item["hard_correct"]
                and item["n"] == n
            )
        tests.append((f, *hypothetical(same, right, hits)))
    tests.append(
        (
            "union",
            *hypothetical(np.logical_or.reduce(all_same), np.logical_or.reduce(all_right), hits),
        )
    )
    tests.append(("perfect", np.full(n, EARLY, int), None))
    ensure(sum(tie) == 0)
    return (
        tests,
        cost,
        dict(
            article=q.number,
            n=n,
            hard=int(hard.sum()),
            correct=int(hits.sum()),
            hard_correct=int(hits[hard].sum()),
            work=sum(cost),
            native=entry["mac"],
            predictions=len(tie) * n,
            changed=sum(tie),
        ),
    )


def inputs():
    check_seals(
        "HORIZON-PANEL",
        "HORIZON-RESULTS",
        "HORIZON-TRIAL-CODE",
        "HORIZON-GRADE-CODE",
        "VELOCITY-FIT-CODE",
        "VELOCITY-LIVE-CODE",
        "VELOCITY-FIT",
        "CREST-PLAN",
        "CREST-LIMIT",
        "CREST-READER",
    )
    score = labels("dev")
    gates, _ = load_models()
    lookup = {
        (int(r["article"]), r["method"], int(r["level"])): numbers(r)
        for r in rows("replay")
        if r["kind"] == "stop" and r["method"] in PLANS
    }
    ensure(len(lookup) == 86 * 56)
    native = [numbers(r) for r in rows("frames") if r["name"] == "native"]
    saved = list(rows("inventory"))
    records = references("dev")
    seen = set()
    for ref, entry, stamp in zip(records, native, saved, strict=True):
        x, data, receipt = read(ref)
        ensure(
            ref.article == entry["article"] == int(stamp["article"])
            and {k: str(v) for k, v in receipt.items()} == stamp
        )
        q = observed(x, data, ref.requests()["tails"])
        ids = ref.labels()
        ensure(len(ids) == len(set(ids)) and not seen.intersection(ids))
        seen.update(ids)
        targets, hard = np.array([score[i] for i in ids], int).T
        flags = hard.astype(bool)
        yield (*validate(q, entry, targets, flags, gates, lookup), flags)
    ensure(len(seen) == N and set(score) == seen)


def collect(generator):
    checked = []
    teacher = {k: [] for k in FAMILIES}
    prices = {k: [] for k in FAMILIES[:-1]}
    count = defaultdict(Counter)
    for tests, cost, doc, hard in generator:
        checked.append(doc)
        for f, d, h in tests:
            teacher[f].append(
                [((END - int(j)) * c, (END - EARLY) * c) for j, c in zip(d, cost, strict=True)]
            )
            count[f, "teacher"].update(map(int, d))
            if h is None:
                ensure(f == "perfect")
                continue
            count[f, "human"].update(map(int, h))
            prices[f].extend(
                [
                    (None if j > END else (int(j) - EARLY) * c, bool(k))
                    for j, c, k in zip(h, cost, hard, strict=True)
                ]
            )
    return checked, teacher, prices, count


def depths(count, n):
    for (f, target), v in count.items():
        total = 0
        for d in (*DEPTHS, END, END + 1):
            if d <= END:
                total += v[d]
            yield dict(method=f, target=target, depth=d if d <= END else 0, n=v[d], by_now=total)
        ensure(sum(v.values()) == n)


def grade(prices, base, correct, difficult):
    least = base * EARLY
    for f, p in prices.items():
        ensure(len(p) == N and sum(h for _, h in p) == HARD)
        start = sum(k == 0 for k, _ in p)
        possible = sum(k is not None for k, _ in p)
        above = sum(h and k == 0 for k, h in p)
        upper = sum(h and k is not None for k, h in p)
        for tol in (0, 1):
            a = correct - (N * tol // 100)
            h = difficult - (HARD * tol // 100)
            data = human(p, a, h)
            ensure(data is not None)
            bill = least + data["hard_fee"] + data["rest_fee"]
            yield dict(
                method=f,
                points=tol,
                total=a,
                hard_target=h,
                immediate=start,
                possible=possible,
                immediate_hard=above,
                possible_hard=upper,
                **data,
                base=least,
                cost=bill,
                speed=NATIVE / bill,
                twice=int(bill * 2 <= NATIVE),
            )


def current():
    caps = [r for r in rows("caps") if r["risk"] == "0.01"]
    ensure([int(x["article"]) for x in caps] == list(range(86)))
    return caps


def solve(f, blocks, base, check, record):
    full = base * END

    @lru_cache(maxsize=None)
    def single(i, cap):
        v = curve(blocks[i], cap)
        other = dynamic(blocks[i], cap)
        ensure(v == other)
        return v

    menu = range(100) if f in ("change", "union", "perfect") else (59, 99)
    for c in menu:
        cap = [len(b) * (c + 1) // 100 for b in blocks]
        group = [single(i, k) for i, k in enumerate(cap)]
        y = combine(group)
        ensure(len(y) == sum(cap) + 1)
        if c == 59:
            for v, b, x in zip(group, blocks, check, strict=True):
                ensure(len(v) - 1 == int(x["max_exits"]) and len(b) == int(x["n"]))
                step = sum(t for a, t in b) // (END - EARLY)
                ensure(step * END - v[-1] == int(x["min_ops"]))
        z = full - y[0]
        d = full - y[min(N // 100, len(y) - 1)]
        last = full - y[-1]
        entry = until_twice(y, full, NATIVE)
        record["calibration"].append(
            dict(
                method=f,
                stories=c,
                cap=sum(cap),
                exact=z,
                allowed=d,
                any=last,
                exact_speed=NATIVE / z,
                allowed_speed=NATIVE / d,
                any_speed=NATIVE / last,
                needed=entry,
            )
        )
        if c not in (59, 99):
            continue
        name = "capped" if c == 59 else "open"
        for i, v in enumerate(group):
            record["books"].append(
                dict(
                    method=f,
                    setting=name,
                    article=i,
                    n=len(blocks[i]),
                    cap=cap[i],
                    protected=v[0],
                    maximum=v[-1],
                    increments="|".join(str(b - a) for a, b in zip(v[:-1], v[1:], strict=True)),
                )
            )
        for j, s in enumerate(y):
            record["frontier"].append(
                dict(method=f, setting=name, changes=j, saved=s, cost=full - s)
            )
        for pct in (0, 1, 2, 5, 10, 100):
            allowance = N * pct // 100
            expense = full - y[min(allowance, len(y) - 1)]
            record["summary"].append(
                dict(
                    method=f,
                    setting=name,
                    percent=pct,
                    changes=allowance,
                    cap=sum(cap),
                    cost=expense,
                    speed=NATIVE / expense,
                    twice=int(expense * 2 <= NATIVE),
                    needed=entry,
                )
            )
    return single.cache_info().currsize


def write(tag, items):
    ensure(len(items) > 0)
    path = FOLDER / f"crest_{tag}.csv"
    with path.open("w", newline="") as s:
        writer = csv.DictWriter(s, fieldnames=items[0].keys())
        writer.writeheader()
        writer.writerows(items)
    print(tag, len(items), flush=True)


def run():
    checked, teacher, prices, count = collect(inputs())
    base = sum(v["work"] for v in checked)
    ensure(
        len(checked) == 86
        and sum(x["n"] for x in checked) == N
        and sum(x["hard"] for x in checked) == HARD
        and base * END + N * VOCAB == NATIVE
    )
    print("verified", len(checked), sum(x["predictions"] for x in checked), flush=True)
    check = current()
    records = defaultdict(list)
    records["checks"] = checked
    records["depths"] = list(depths(count, N))
    records["grades"] = list(
        grade(
            prices,
            base,
            sum(x["correct"] for x in checked),
            sum(x["hard_correct"] for x in checked),
        )
    )
    total = 0
    for f in FAMILIES:
        work = solve(f, teacher[f], base, check, records)
        total += work
        print(f, work, flush=True)
    for k, data in records.items():
        write(k, data)
    print("dynamic checks", total, flush=True)


if __name__ == "__main__":
    ensure(len(sys.argv) == 1)
    run()
