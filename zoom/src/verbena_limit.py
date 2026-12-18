"""Necessary certificate prices conditional on all the actual replies. Not an online rule."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

from .guten import check
from .verbena import CAP, UNIT, atoms, dice, paths, scales, solver

NAMES = ("returned", "essential", "grant", "fresh", "observed")
UNITS = ("calls", "inputs")


@lru_cache(maxsize=None)
def change(a, b, c):
    """Greatest signed advantage contribution of any one unpaid vote."""
    out = 0
    for length in range(1, CAP + 1):
        more = min(a - c, length)
        common = min(c, length - more)
        u = 2 * UNIT // (a + length)
        v = 2 * UNIT // (b + length)
        out = max(out, more * u + common * max(0, u - v))
    return out


def certified(menu, bags, paid):
    v = solver(menu.weights, menu.edges)
    for h, row in enumerate(menu.ids):
        for j, i in enumerate(row):
            if i in paid:
                v.observe(h, j, bags[i])
    return v.status(True)


def required(menu, bags, returned):
    keep = set(returned)
    total = set(range(len(menu.inputs)))
    for i in total - returned:
        if not certified(menu, bags, total - {i})[0]:
            keep.add(i)
    return keep


def ceiling(menu, home, K):
    # For each possible node, grant the best completion on the other levels with their
    # actual scores. A competing path earlier in the tie order must be strictly worse.
    units = scales(menu.weights)
    values = []
    for ids, w in zip(menu.ids, menu.weights, strict=True):
        values.append([sum(K[a][b] * v for b, v in zip(ids, w, strict=True)) for a in ids])
    costs = [
        [u * (row[home[h]] - z) for z in row]
        for h, (u, row) in enumerate(zip(units, values, strict=True))
    ]
    tails = [[None] * len(row) for row in costs]
    order = home[::-1]
    for p in paths(menu.edges):
        x, y, z = costs[0][p[0]], costs[1][p[1]], costs[2][p[2]]
        c = x + y + z - int(p[::-1] < order)
        check(c >= 0)
        for h, a in enumerate((x, y, z)):
            old = tails[h][p[h]]
            t = (c - a) // units[h]
            if old is None or t < old:
                tails[h][p[h]] = t
    for h, row in enumerate(tails):
        check(row[home[h]] == 0)
    return tails


def ticket(keys, price):
    return len(keys), sum(price[i] for i in keys)


def higher(x, y):
    return max(x[0], y[0]), max(x[1], y[1])


class Cover:
    def __init__(self, gain, price):
        self.gain = gain
        self.price = price
        self.n = sorted(gain, key=gain.__getitem__, reverse=True)
        s = max(price) ** 2
        # The smallest possible positive difference of two ratios is at least 1/s.
        self.t = sorted(gain, key=lambda i: (gain[i] * s) // price[i], reverse=True)

    def remaining(self, need, paid=()):
        """Whole calls and rounded-up fractional input tokens, minimized separately."""
        if need <= 0:
            return 0, 0
        count = total = 0
        r = need
        for i in self.n:
            if i not in paid:
                r -= self.gain[i]
                count += 1
                if r <= 0:
                    break
        if r > 0:
            return 10**12, 10**18
        for i in self.t:
            if i in paid:
                continue
            u = self.gain[i]
            if u >= need:
                total += (need * self.price[i] + u - 1) // u
                break
            need -= u
            total += self.price[i]
        return count, total

    def optional(self, demand):
        """For each rival j, either purchase j or meet its lower bound on reduction."""
        todo = sorted((i for i in demand if demand[i] > 0), key=demand.__getitem__, reverse=True)
        result = ticket(todo, self.price)
        paid = set()
        x = y = z = 0
        for i in todo:
            u, v = self.remaining(demand[i] - z, paid)
            result = min(result[0], u + x), min(result[1], v + y)
            paid.add(i)
            x += 1
            y += self.price[i]
            z += self.gain[i]
            if x >= result[0] and y >= result[1]:
                break
        return result


def layer(ids, w, limit, p, K, bags, paid, price):
    unknown = set(ids) - paid
    if not unknown:
        return [(0, 0)] * 3
    mass = Counter()
    for i, z in zip(ids, w, strict=True):
        mass[i] += z
    q = ids[p]
    b = len(bags[q])
    total = sum(w)
    options = [
        (i, j, m)
        for i, (j, m) in enumerate(zip(ids, limit, strict=True))
        if m is not None and j != q
    ]
    if not options:
        return [(0, 0)] * 3
    observed = (0, 0)

    def data(alt):
        if alt is None:
            # A fresh atom, disjoint from every actual response.
            d = UNIT
            table = {u: d + K[q][u] for u in mass}
            self_adv = UNIT
        else:
            d = change(len(bags[alt]), b, len(bags[alt] & bags[q]))
            table = {u: d - K[alt][u] + K[q][u] for u in mass}
            self_adv = K[alt][alt] - K[q][alt]
        check(min(table.values()) >= 0)
        needed = total * d - sum(mass[u] * table[u] for u in mass if u in paid)
        gain = {u: mass[u] * table[u] for u in unknown}
        return d, table, self_adv, needed, gain

    used = {}
    for i, k, t in options:
        # Even if this node is still unknown, grant its actual vote. Leave
        # other hidden nodes with the same identity free until that prompt is bought.
        if k not in used:
            used[k] = data(k)
        _, table, _, needed, gain = used[k]
        amount = needed - t
        if k in unknown:
            amount -= w[i] * table[k]
            gain = gain.copy()
            gain[k] -= w[i] * table[k]
        if amount > 0:
            observed = higher(observed, Cover(gain, price).remaining(amount))

    def threats(alt):
        d, _, self_adv, needed, gain = data(alt)
        targets = {}
        for i, k, t in options:
            if k in unknown:
                amount = needed - t - w[i] * (d - self_adv)
                targets[k] = max(targets.get(k, 0), amount)
        return Cover(gain, price).optional(targets)

    fresh = higher(observed, threats(None))
    severe = fresh
    choices = {}
    for i in mass:
        if bags[i] and bags[i] != bags[q]:
            choices.setdefault(bags[i], i)
    for i in choices.values():
        severe = higher(severe, threats(i))
    check(severe[0] <= len(unknown) and severe[1] <= sum(price[i] for i in unknown))
    return observed, fresh, severe


def merge(subsets, minimum, price):
    best = (0, 0)
    for size in (1, 2, 3):
        for group in combinations(range(3), size):
            counts = Counter(i for h in group for i in subsets[h])
            repetitions = [i for i, n in counts.items() for _ in range(n - 1)]
            a, b = ticket(repetitions, price)
            best = higher(
                best, (sum(minimum[h][0] for h in group) - a, sum(minimum[h][1] for h in group) - b)
            )
    return best


def prices(menu, answers, home):
    code = {}
    bags = tuple(frozenset(atoms(a, code)) for a in answers)
    all_ids = set(range(len(bags)))
    p = tuple(map(int, home))
    ok, actual, *_ = certified(menu, bags, all_ids)
    check(ok and p == tuple(actual))
    K = [[dice(a, b) for b in bags] for a in bags]
    lim = ceiling(menu, p, K)
    outputs = menu.path(p)
    paid = required(menu, bags, outputs)
    price = menu.inputs
    base = ticket(paid, price)
    result = [ticket(outputs, price), base]
    groups = []
    sets = []
    for h, v in enumerate(menu.ids):
        sets.append(set(v) - paid)
        groups.append(layer(v, menu.weights[h], lim[h], p[h], K, bags, paid, price))
    for k in range(3):
        x, y = merge(sets, [row[k] for row in groups], price)
        result.append((base[0] + x, base[1] + y))
    check(all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(result, result[1:], strict=False)))
    return result
