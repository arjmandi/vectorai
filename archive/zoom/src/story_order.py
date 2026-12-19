"""Convert price blocks to one schedule that commutes with changing chapter."""

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Schedule:
    blocks: list
    queue: np.ndarray
    word: np.ndarray
    position: np.ndarray
    price: np.ndarray

    def restrict(self, begin, end):
        return Schedule.prepare(
            [g for g in self.blocks if begin <= g[0] < end], self.word, self.price
        )

    @classmethod
    def prepare(cls, blocks, cost, price):
        owner = np.empty(0, int) if not blocks else np.concatenate(blocks)
        mass = np.array([cost[v].sum() for v in blocks], int)
        return cls(blocks, owner, cost, np.cumsum(mass), price)

    def cut(self, cap):
        if not isinstance(cap, (np.integer, int)) or cap < 0:
            raise ValueError("Check cap")
        k = int(np.searchsorted(self.position, cap, side="right"))
        return np.sort(self.queue[: sum(map(len, self.blocks[:k]))])

    def ranks(self):
        ans = np.full(len(self.word), -1, int)
        for i, b in enumerate(self.blocks):
            ans[b] = i
        return ans


def chapter(cost, rate, start, end, limits):
    """Make each child schedule once, retaining the relative priority of deferred items."""
    order = np.argsort(-rate[start:end], kind="stable") + start
    blocks = np.split(order, np.flatnonzero(np.diff(rate[order])) + 1)
    target = []
    spent = 0
    for cap in limits:
        next_blocks = []
        for i, block in enumerate(blocks):
            if spent >= cap:
                next_blocks.extend(blocks[i:])
                break
            charge = cost[block].sum()
            if charge + spent <= cap:
                spent += charge
                target.append(block)
            else:
                next_blocks.append(block)
        blocks = next_blocks
    return target + blocks


def merge(cost, rate, children, limits):
    """Only queue heads can compete. A blocked queue waits until the next threshold."""
    index = [0] * len(children)
    active = []
    out = []

    def expose(k):
        j = index[k]
        if j == len(children[k]):
            return
        i = int(children[k][j][0])
        heapq.heappush(active, (-rate[i], i, k))

    for k in range(len(children)):
        expose(k)
    total = 0
    for cap in [*limits, int(cost.sum())]:
        held = []
        while active:
            event = heapq.heappop(active)
            k = event[2]
            block = children[k][index[k]]
            amount = int(cost[block].sum())
            if total + amount > cap:
                held.append(event)
                continue
            out.append(block)
            total += amount
            index[k] += 1
            expose(k)
            if total >= cap:
                break
        for e in held:
            heapq.heappush(active, e)
    if active or total != cost.sum():
        raise ArithmeticError("Interrupted merge")
    return out


def schedule(cost, rate, section, book=(256, 640, 1024), local=(64, 144, 256), local_rate=None):
    """Serve all word budgets by one book order. The limits only guide packing."""
    c = np.asarray(cost)
    rate = np.asarray(rate, float)
    group = np.asarray(section)
    secondary = rate if local_rate is None else np.asarray(local_rate, float)
    if (
        c.ndim != 1
        or not c.size
        or c.dtype.kind not in "iu"
        or (c <= 0).any()
        or any(x.shape != c.shape for x in (rate, group, secondary))
        or not np.isfinite(rate).all()
        or not np.isfinite(secondary).all()
        or group.dtype.kind not in "iu"
        or group[0] != 0
        or not np.isin(np.diff(group), [0, 1]).all()
    ):
        raise ValueError("Expected finite prices and consecutive regions")
    for caps in (book, local):
        if sorted(set(caps)) != list(caps) or any(type(t) is not int or t < 0 for t in caps):
            raise ValueError("Expected strictly increasing limits")
    boundary = np.r_[0, np.flatnonzero(np.diff(group)) + 1, len(c)]
    children = [
        chapter(c, secondary, a, b, local) for a, b in zip(boundary[:-1], boundary[1:], strict=True)
    ]
    decision = Schedule.prepare(merge(c, rate, children, book), c, rate)
    r = decision.ranks()
    for queue in children:
        if len(queue) > 1 and (np.diff(r[[block[0] for block in queue]]) <= 0).any():
            raise ArithmeticError("Chapter order changed")
    return decision
