"""Separate a fixed numerical grouping of wordpieces from a moving queue of requests."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .beacon import require

GROUP = 4096
WORKERS = (1, 3, 5)
MODES = ("serial", "parallel", *(f"{method}{k}" for method in ("stream", "two") for k in WORKERS))


class Buffer:
    """Forward each input row once, in the same consecutive groups as Map.forward."""

    def __init__(self, op, pool):
        self.op = op
        self.pool = pool
        self.pending = deque()
        self.inputs = deque()
        self.received = 0
        self.sent = 0
        self.used = 0
        self.closed = False
        self.dtype = None

    def send(self, n):
        block = []
        left = n
        while left:
            rows = self.inputs.popleft()
            take = min(left, len(rows))
            block.append(rows[:take])
            left -= take
            if len(rows) > take:
                self.inputs.appendleft(rows[take:])
        data = np.concatenate(block)
        self.pending.append((self.pool.submit(self.op.forward, data, True), 0, n))
        self.sent += n

    def offer(self, x):
        require(
            not self.closed and x.ndim == 2 and x.shape[1] == 384 and len(x) > 0, "Empty or closed"
        )
        if self.dtype is None:
            self.dtype = x.dtype
        require(self.dtype == x.dtype, "Projection precision changed")
        self.inputs.append(x)
        self.received += len(x)
        while self.received - self.sent >= GROUP:
            self.send(GROUP)

    def finish(self):
        require(not self.closed and self.received > 0, "No more input expected")
        if self.sent < self.received:
            self.send(self.received - self.sent)
        self.closed = True

    def available(self):
        return self.sent - self.used

    def take(self, n):
        require(0 < n <= self.available(), "Projection has not been submitted")
        left = n
        t = np.empty((n, 64), "f")
        gates = np.empty(n, "f")
        while left:
            job, k, limit = self.pending.popleft()
            q, g = job.result()
            demand = min(limit - k, left)
            start = n - left
            t[start : start + demand] = q[k : k + demand]
            gates[start : start + demand] = g[k : k + demand]
            if k + demand < limit:
                self.pending.appendleft((job, k + demand, limit))
            left -= demand
        self.used += n
        return t, gates

    def complete(self):
        require(
            self.closed
            and self.received == self.sent == self.used
            and not self.pending
            and not self.inputs,
            "Pending rows",
        )


@dataclass(frozen=True)
class Plan:
    mode: str
    seconds: float


def choose(pilot, rows, names=MODES):
    """The mini-queue and all three full runs must reproduce the numerical reference."""
    from .fir import select

    require(
        len(pilot) == len(names) and set(r["reader"] for r in pilot) == set(names),
        "Pilot schedules",
    )
    ok = {r["reader"]: int(r["equal"]) for r in pilot}
    selected = select(rows, names, "reader")
    for item in selected:
        item["pilot"] = ok[item["method"]]
        item["eligible"] *= item["pilot"]
        item["chosen"] = 0
    winner = min((r for r in selected if r["eligible"]), key=lambda r: r["seconds"])
    winner["chosen"] = 1
    return selected, Plan(winner["method"], winner["seconds"])
