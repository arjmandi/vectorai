"""Exact optimistic cost at every number of permitted errors. See §§777–779."""

from heapq import heapify, heappop, heappush
from itertools import accumulate


def ensure(test):
    if not test:
        raise ValueError("Check optimistic cost problem")


def check(costs, cap):
    ensure(type(cap) is int and 0 <= cap <= len(costs))
    for a, b in costs:
        ensure(type(a) is int and type(b) is int and 0 <= a <= b)


def curve(costs, cap):
    """Greatest saving on at most cap items with 0,...,cap unrestricted items."""
    check(costs, cap)
    ids = sorted(range(len(costs)), key=lambda i: -costs[i][0])
    paid = set(ids[:cap])
    unused = [(-costs[i][1], i) for i in ids[cap:]]
    weakest = [(costs[i][0], i) for i in paid]
    upgrade = [(costs[i][0] - costs[i][1], i) for i in paid]
    for x in (unused, weakest, upgrade):
        heapify(x)
    out = [sum(v for v, i in weakest)]
    while paid:
        while upgrade[0][1] not in paid:
            heappop(upgrade)
        while weakest[0][1] not in paid:
            heappop(weakest)
        diff, k = upgrade[0]
        if unused and -unused[0][0] - weakest[0][0] > -diff:
            lost, i = heappop(weakest)
            win, j = heappop(unused)
            paid.remove(i)
            heappush(unused, (-costs[i][1], i))
            out.append(out[-1] - win - lost)
        else:
            paid.remove(k)
            out.append(out[-1] - diff)
    ensure(
        len(out) == cap + 1 and out[-1] == sum(sorted((v for a, v in costs), reverse=True)[:cap])
    )
    deltas(out)
    return out


def deltas(v):
    ensure(v and v[0] >= 0)
    d = [b - a for a, b in zip(v[:-1], v[1:], strict=True)]
    ensure(d == sorted(d, reverse=True) and (not d or d[-1] >= 0))
    return d


def combine(series):
    """Merge the best remaining gains. Earlier ties in each block arrive first."""
    ensure(len(series) > 0)
    gains = sorted((d for v in series for d in deltas(v)), reverse=True)
    return list(accumulate(gains, initial=sum(v[0] for v in series)))


def dynamic(costs, cap):
    """Independent slow check. Leave, protect or use one error for the next item."""
    check(costs, cap)
    states = {(0, 0): 0}
    for a, b in costs:
        after = dict(states)
        for (used, d), v in states.items():
            if used >= cap:
                continue
            for k, bonus in ((d, a), (d + 1, b)):
                pair = used + 1, k
                after[pair] = max(after.get(pair, -1), v + bonus)
        states = after
    return [states[cap, k] for k in range(cap + 1)]


def human(prices, overall, difficult):
    """Each entry is a (least additional price to be correct or None, hard flag) pair."""
    ensure(type(overall) is int and type(difficult) is int and min(overall, difficult) >= 0)
    base = hard = 0
    easy = []
    tough = []
    for p, flag in prices:
        ensure(type(flag) is bool and (p is None or type(p) is int and p >= 0))
        if p == 0:
            base += 1
            hard += int(flag)
        elif p is not None:
            (tough if flag else easy).append(p)
    low = max(0, difficult - hard)
    more = max(0, overall - base - low)
    tough.sort()
    if low > len(tough) or more > len(tough) + len(easy) - low:
        return None
    rest = sorted([(p, 0) for p in easy] + [(p, 1) for p in tough[low:]])[:more]
    return dict(
        correct=base + low + more,
        hard=hard + low + sum(v for p, v in rest),
        bought=low + more,
        required=low,
        hard_fee=sum(tough[:low]),
        rest_fee=sum(p for p, v in rest),
    )


def until_twice(savings, full, native):
    ensure(type(full) is int and type(native) is int and 0 < full <= native and full > savings[-1])
    deltas(savings)
    return next((d for d, v in enumerate(savings) if 2 * (full - v) <= native), -1)
