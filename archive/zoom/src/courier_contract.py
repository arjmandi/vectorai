"""Fixed service comparisons, independent order audit and wordpiece accounting."""

from dataclasses import replace

import numpy as np

from .recheck import Plan, Probe

CONTROL = ("fixed8", "need_direct_protected", "need_core_protected", "need_core_protected_use_path")
JOBS = ("part1", "part2", "part3")
COLS = ("doc", "left", "right", "visits", "tokens", "rank")
BATCH = 32
BLOCK = 128
SEED = 304912


def decode(name):
    kind, w, d, task, route, cap, premium, share = name.split("_")
    return Plan(Probe(kind, int(w), int(d)), task, route, int(cap), int(premium), int(share))


def proposals(rows):
    def get(group, name):
        (k,) = [x["name"] for x in rows if x["group"] == group and str(x["choice"]) == name]
        return decode(k)

    last = get("route", "last")
    decay = get("kind", "decay")
    result = dict(
        primary=get("all", "all"),
        low=get("cap", "128"),
        last=last,
        transported=decay,
        unassisted=get("kind", "plain"),
    )
    for route in ("paired", "free", "score"):
        result["last_" + route] = replace(last, route=route, share=100)
    for code in ("average", "local", "plain", "original"):
        p = replace(decay.probe, kind=code, depth=12 if code == "original" else decay.probe.depth)
        result["transported_" + code] = replace(decay, probe=p)
    return result


def selection(rows):
    choices = {}
    for name, p in proposals(rows).items():
        choices.setdefault(p.name, []).append(name)
    return choices


def tags(replies):
    return np.array(
        [[v.passage, v.left, v.right, v.visits, v.tokens, v.rank - 1] for v in replies], "i"
    )


def validate(t, slots):
    if t.ndim != 2 or t.shape[1] != len(COLS) or not len(t) or t.dtype.kind not in "iu":
        raise ValueError("Check return shape")
    d, left, r, count, fee, j = t.T
    if np.any(
        (d < 0)
        | (d >= slots)
        | (left < 0)
        | (left >= r)
        | (count < 1)
        | (count > 9)
        | (fee < count)
        | (j < 0)
        | (j > 7)
    ):
        raise ValueError("Check return values")


def verify_words(pages, replies):
    validate(tags(replies), len(pages))
    for reply in replies:
        page = pages[reply.passage]
        if (
            reply.right > len(page)
            or reply.answer != page[reply.left : reply.right]
            or not reply.answer.strip()
        ):
            raise ArithmeticError("Incorrect source coordinates")


def validate_lists(ids, order):
    if (
        ids.ndim != 2
        or ids.shape[1] != 8
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or ids.min() < 0
        or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
        or ids.shape != order.shape
        or order.dtype.kind not in "iu"
        or not np.all(np.sort(order, axis=1) == np.arange(8))
    ):
        raise ValueError("Invalid candidate list")


def independently_padded(prices, size):
    cost = sorted(map(int, prices), reverse=True)
    total = 0
    while cost:
        part = cost[-size:]
        del cost[-size:]
        total += len(part) * ((max(part) + 7) // 8) * 8
    return total


def audit(plan, latest, text, log, qlength, dlength, batch=BATCH):
    ids, a, orders, sale = latest
    n = len(qlength)
    row = np.arange(n)
    order = np.argsort(-(a["prior"] + 2 * a["head"][:, :, 2]), kind="stable")
    validate_lists(ids, order)
    leader = order[:, 0]
    if not (
        n == len(ids) == len(text)
        and 1 <= len(orders) <= 3
        and np.array_equal(qlength, a["question"])
        and np.array_equal(dlength[ids], a["lengths"])
        and np.array_equal(text[:, 0], ids[row, text[:, 5]])
    ):
        raise ArithmeticError("Query, document or returned rank changed")
    fee = np.zeros(n, int)
    visits = np.zeros(n, int)
    mask = np.zeros((n, 8), bool)
    replies = np.full((n, 8, 5), np.nan)
    total_pad = 0
    for wave, (i, j, y, c, pad) in enumerate(orders):
        width = 384 if wave else plan.probe.width
        if (
            i.ndim != 1
            or i.shape != j.shape
            or not len(i)
            or len(np.unique(8 * i + j)) != len(i)
            or not np.isfinite(y).all()
            or np.any((y[:, 0] < 0) | (y[:, 0] >= y[:, 1]))
            or not np.array_equal(
                c, np.minimum(384, 3 + qlength[i] + np.minimum(width, dlength[ids[i, j]]))
            )
            or pad != independently_padded(c, batch)
        ):
            raise ArithmeticError("Invalid per-wave charge")
        np.add.at(fee, i, c)
        np.add.at(visits, i, 1)
        total_pad += pad
        if wave == 0:
            if not np.array_equal(i, row) or not np.array_equal(j, leader) or y.shape != (n, 17):
                raise ArithmeticError("Invalid initial request")
            initial = y
            first = c.copy()
            first_pad = pad
        else:
            if mask[i, j].any() or y.shape != (len(i), 5):
                raise ArithmeticError("Repeated complete read")
            mask[i, j] = True
            replies[i, j] = y
    costs = 12 * fee - (12 - plan.probe.depth) * first
    paid = mask[row, text[:, 5]]
    if not (
        np.array_equal(text[:, 3], visits)
        and np.array_equal(text[:, 4], fee)
        and np.array_equal(sale.initial, first)
        and np.array_equal(mask, sale.visited)
        and np.array_equal(sale.layers, costs)
        and np.array_equal(sale.full_read, paid)
        and np.array_equal(sale.pick, text[:, 5])
        and np.array_equal(text[:, 1:3], sale.quote)
        and np.all(paid | (text[:, 5] == leader))
        and np.array_equal(
            sale.quote, np.where(paid[:, None], replies[row, text[:, 5], :2], initial[:, :2])
        )
    ):
        raise ArithmeticError("Paid reply or charge changed")
    # Independent comparison for cases where the first article was bought in full.
    strong = mask[row, leader]
    grades = a["prior"] + 1.5 * (replies[:, :, 2] - 0.5 * replies[:, :, 3])
    if not np.array_equal(np.where(mask, grades, -np.inf).argmax(1)[strong], sale.pick[strong]):
        raise ArithmeticError("Missing stronger reply")
    if plan.route == "paired" and np.any(~strong & mask.any(1)):
        raise ArithmeticError("Unpaired set")
    if plan.route == "last" and np.any(strong != sale.late):
        raise ArithmeticError("Leader out of order")
    if not (
        log["reads"] == log["pairs"] == visits.sum()
        and log["tokens"] == log["raw"] == fee.sum()
        and log["layers"] == costs.sum() <= 12 * n * plan.cap
        and log["padded_layers"] == 12 * total_pad - (12 - plan.probe.depth) * first_pad
        and log["padded"] == total_pad
        and log["waves"] == len(orders)
        and log["opening_tokens"] == first.sum()
        and log["opening_padded"] == first_pad
        and log["secondary"] == mask.sum()
        and log["first_full"] == strong.sum()
        and log["chosen_full"] == paid.sum()
    ):
        raise ArithmeticError("Invalid request totals")
    return np.stack((ids, order), axis=1).astype("i")
