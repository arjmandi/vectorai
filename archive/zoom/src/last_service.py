"""Independent, fresh-request retrieval for the two resolutions of a novel."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .last import RULES
from .last_live import best, execute, query

PLAIN = ("bm", "original", "word", "offset", "fine")
SHORT = {"lex32": 32, "lex128": 128, "lex512": 512, "compressed128": 128, "compressed512": 512}
TARGETS = ("rate12", "reference")
READERS = PLAIN + tuple(SHORT) + tuple(name + "_" + r for name in TARGETS for r in RULES)
WARM = "Which of the witnesses was present when the first event took place?"
CUT = 8


def resources(arm):
    if arm not in READERS:
        raise ValueError("Check policy")
    if arm in PLAIN:
        return (arm,)
    if arm in SHORT:
        return ("bm", "fine" if arm.startswith("compressed") else "original")
    return ("word", "fine" if arm.startswith("rate12") else "original")


def schedule(n, b):
    if n < 1 or b < 0:
        raise ValueError("Invalid batch")
    rng = np.random.default_rng(43333 + b)
    order = rng.permutation(n)
    methods = [rng.permutation(len(READERS)) for _ in range(n)]
    for trial in range(2):
        direction = 1 - 2 * trial
        for index in order[::direction]:
            for ordinal, j in enumerate(methods[int(index)][::direction]):
                yield trial, int(index), ordinal, READERS[int(j)]


@dataclass
class Reply:
    ids: tuple
    excerpts: tuple
    times: dict
    depth: int
    calls: int

    def confirm(self, texts):
        if (
            len(self.ids) != CUT
            or len(set(self.ids)) != CUT
            or len(self.excerpts) != CUT
            or any(
                i < 0 or i >= len(texts) or value != texts[i].encode("utf-8")
                for i, value in zip(self.ids, self.excerpts, strict=True)
            )
            or not CUT <= self.depth <= len(texts)
            or not 1 <= self.calls <= self.depth
        ):
            raise ValueError("Bad retrieval")


class Book:
    def __init__(self, encoder, docs, indexes, prices, step):
        self.encoder = encoder
        self.docs = docs
        self.mem = indexes
        self.prices = prices
        self.step = step
        if not len(docs) >= 32 or set(indexes) != set(PLAIN):
            raise ValueError("Check indexes and documents")

    def serve(self, s, arm):
        start = perf_counter_ns()
        q = None if arm == "bm" else query(self.encoder(s))
        before = perf_counter_ns()
        calls = 1
        depth = len(self.docs)
        if arm in PLAIN:
            if arm == "bm":
                y = self.mem[arm].single(s)
            elif arm == "original":
                y = self.mem[arm].full(q, self.step)
            else:
                y = self.mem[arm].full(q)
            ids = best(y, CUT)
            mid = perf_counter_ns()
        elif arm in SHORT:
            depth = min(SHORT[arm], len(self.docs))
            initial = best(self.mem["bm"].single(s), depth)
            mid = perf_counter_ns()
            fine = self.mem[resources(arm)[1]].prepare(q)
            y = fine.read(initial)
            ids = initial[np.lexsort((initial, -y))[:CUT]]
        else:
            main, target = resources(arm)
            cheap = self.mem[main].full(q)
            mid = perf_counter_ns()
            family, rule = arm.split("_", 1)
            t = self.prices[family][(0.05, rule)]
            walk = execute(cheap, self.mem[target].prepare(q), CUT, rule, t)
            ids = walk.order
            depth = walk.depth
            calls = walk.calls
        ranked = perf_counter_ns()
        key = tuple(map(int, ids))
        response = tuple(self.docs[j].encode("utf-8") for j in key)
        end = perf_counter_ns()
        return Reply(
            key,
            response,
            dict(
                seconds=(end - start) * 1e-9,
                encode=(before - start) * 1e-9,
                first=(mid - before) * 1e-9,
                second=(ranked - mid) * 1e-9,
                display=(end - ranked) * 1e-9,
            ),
            depth,
            calls,
        )


def stages(b, words, events):
    # All measured writer and startup stages except shared training.
    count = {}
    for r in events:
        if int(r["book"]) != b:
            continue
        if r["event"] in count:
            raise ValueError("Duplicate event")
        count[r["event"]] = float(r["seconds"])
    value = {arm: 0.0 for arm in READERS}
    for arm in READERS:
        take = resources(arm)
        if arm != "bm":
            value[arm] += words["original"]
        needs = [g for g in take if g in ("word", "offset", "fine")]
        if needs:
            value[arm] += words["codes"] + sum(
                count[key] for key in ("load", "word_groups", "teacher_gradients")
            )
        for k in needs:
            tag = "rate12" if k == "fine" else k
            value[arm] += sum(
                count[j + "_" + tag] for j in ("design", "support", "write", "verify")
            )
    return value
