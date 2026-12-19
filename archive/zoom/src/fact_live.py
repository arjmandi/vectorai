"""Run a question batch without references or previous answers."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import orjson

from .fact_decide import Evidence
from .fact_document import output
from .fact_lists import candidates, deliver, eligible, operand, scores
from .fact_offer import charge, predict, proposal
from .fact_read import Location, Request
from .fact_time import expand
from .two_reader import Panel
from .two_titles import collapse
from .twowiki import separated


@dataclass(frozen=True)
class Config:
    writer: str
    mode: str = "pair"
    route: str = "alias"
    method: str = "one"
    prior: bool = True
    count: int = 16
    screen: bool = True
    prepay: bool = False

    def __post_init__(self):
        if self.prepay and self.mode not in ("source", "raw"):
            raise ValueError("Check preload")
        if self.method == "many" and (not self.prior or self.mode not in ("raw", "batch")):
            raise ValueError("Use the appropriate multi-valued cache")
        if self.method not in (
            "one",
            "many",
            "joint",
            "confidence",
            "risk",
            "all",
            "none",
            "memory",
        ):
            raise ValueError("Check service")
        if self.method in ("joint", "confidence", "risk", "all", "none") and (
            self.mode not in ("batch", "raw") or not self.prior
        ):
            raise ValueError("Missing complete proposal information")
        if self.method == "memory" and not self.prior:
            raise ValueError("Empty dictionary")


def prior(part, history):
    if history is not None:
        stored = part.facts(history)
        if stored:
            j, x, y = stored[0]
            return j, x, y, part.lines[j][x:y]
    return None


def nominate(q, titles):
    p = Panel(q, *collapse(q))
    p.nominate([i for i, t in enumerate(p.names) if t in titles])
    if len(p.ids) != len(set(titles)):
        raise ValueError("Missing title")
    return p


def wire(result):
    text, spans, selected, labels, op = result[:5]
    return orjson.dumps((text, spans, selected, labels, op))


def detail(q, encoded, level):
    """Expand a serialized claim without a new reader call."""
    text, spans, chosen, labels, op = orjson.loads(encoded)
    if level == 0:
        return text
    if level == 1:
        return text, spans, labels, op
    table = dict(zip(*collapse(q), strict=True))
    for title, j, x, y, v in spans:
        if table[title][j][x:y] != v:
            raise ValueError("Incompatible source")
    if level == 2:
        return text, [(t, j, table[t][j]) for t, j in chosen]
    if level == 3:
        return text, [(t, table[t]) for t in sorted({t for t, j in chosen})]
    raise ValueError("Check level")


class Session:
    def __init__(
        self,
        config,
        router,
        registry,
        dictionary,
        writer,
        terms=None,
        selector=None,
        teacher=None,
        gate=None,
        price=0.0,
    ):
        self.config = config
        self.router = router
        self.registry = registry
        self.dictionary = dictionary
        self.writer = writer
        self.terms = terms
        self.selector = selector
        self.teacher = teacher
        self.gate = gate
        self.price = price
        self.stats = Counter()

    def one(self, panels, frames):
        history = self.registry if self.config.prior else None
        jobs = []
        collected = []
        for i, (p, f) in enumerate(zip(panels, frames, strict=True)):
            parts = Request.from_question(p, f)
            fixed = [prior(a, history) for a in parts]
            collected.append((parts, fixed))
            self.stats["slots"] += len(parts)
            self.stats["prior"] += sum(x is not None for x in fixed)
            for j, (a, x) in enumerate(zip(parts, fixed, strict=True)):
                if x is None or not self.config.screen:
                    jobs.append((i, j, a))
        if self.config.method != "memory":
            parts = tuple(a for _, _, a in jobs)
            if self.config.mode in ("raw", "batch"):
                self.writer.write(parts)
                raw = [Location.fetch(self.writer, a).top("peak") for a in parts]
            else:
                raw = self.writer.quote(parts)
            for (i, j, _a), x in zip(jobs, raw, strict=True):
                chosen = collected[i][1]
                if chosen[j] is None:
                    chosen[j] = x
        return [
            output(f, parts, quotes, self.dictionary, history)
            for f, (parts, quotes) in zip(frames, collected, strict=True)
        ]

    def many(self, panels, frames):
        todo = []
        groups = []
        actions = []
        fixed = []
        for p, f in zip(panels, frames, strict=True):
            row = expand(f, Request.from_question(p, f))
            groups.append(row)
            op = operand(f, row)
            known = [prior(a, self.registry) for a in row]
            fixed.append([(x,) if x else () for x in known])
            self.stats["slots"] += len(row)
            self.stats["prior"] += sum(x is not None for x in known)
            current = []
            for j, (a, q) in enumerate(zip(row, known, strict=True)):
                if not q or not self.config.screen or eligible(a, op):
                    todo.append(a)
                    current.append((j, a, op))
            actions.append(current)
        self.writer.write(todo)
        fields_ = [
            [
                candidates(a, self.writer, self.registry, self.terms, op, self.config.count)
                for _, a, op in selected
            ]
            for selected in actions
        ]
        estimates = scores(self.selector, fields_)
        for queries, items, probs, row in zip(actions, fields_, estimates, fixed, strict=True):
            for (j, _, _op), field, prob in zip(queries, items, probs, strict=True):
                row[j] = field.choose(prob, self.dictionary, 0.50, self.config.count, True)
                self.stats["candidates"] += len(field.choices)
                self.stats["refined"] += 1
        return [
            deliver(f, parts, picks, self.dictionary, self.registry)
            for f, parts, picks in zip(frames, groups, fixed, strict=True)
        ]

    def switch(self, panels, frames):
        method = self.config.method
        jobs = [Request.from_question(p, f) for p, f in zip(panels, frames, strict=True)]
        self.writer.write([part for row in jobs for part in row])
        proposals = [
            Evidence(
                tuple(row),
                tuple(prior(a, self.registry) for a in row),
                {"first": tuple(Location.fetch(self.writer, a) for a in row)},
            )
            for row in jobs
        ]
        use = method not in ("none", "all")
        if use:
            groups = []
            for a in proposals:
                inputs = [
                    proposal(loc, slot, self.registry, self.terms)
                    for loc, slot in zip(a.locations["first"], a.store, strict=True)
                ]
                groups.append(inputs)
            bills = predict(self.gate, groups)
        replace = []
        result = []
        for i, a in enumerate(proposals):
            quotes = list(a.peak("first"))
            result.append(quotes)
            if use:
                mask = charge(bills[i], method, self.price)
            elif method == "all":
                mask = sum(1 << j for j, x in enumerate(a.store) if not x)
            else:
                mask = 0
            self.stats["slots"] += len(quotes)
            self.stats["prior"] += sum(x is not None for x in a.store)
            for j, part in enumerate(a.parts):
                if mask >> j & 1:
                    if a.store[j]:
                        raise ArithmeticError("Redundant call")
                    replace.append((i, j, part))
                    self.stats["purchase"] += len(a.locations["first"][j].source.ids)
        if replace:
            raw = self.teacher.quote(tuple(a for _, _, a in replace))
            for (i, j, _), x in zip(replace, raw, strict=True):
                result[i][j] = x
        return [
            output(f, part, quotes, self.dictionary, self.registry)
            for f, part, quotes in zip(frames, jobs, result, strict=True)
        ]

    def batch(self, panel):
        t0 = perf_counter()
        questions = [separated(x)[0] for _, x in panel]
        frames, names, pending = self.router.choose(questions)
        self.stats["backup"] += len(pending)
        panels = [nominate(q, t) for q, t in zip(questions, names, strict=True)]
        t1 = perf_counter()
        if self.config.method in ("one", "memory"):
            result = self.one(panels, frames)
        elif self.config.method == "many":
            result = self.many(panels, frames)
        else:
            result = self.switch(panels, frames)
        t2 = perf_counter()
        data = [wire(r) for r in result]
        self.stats.update(
            questions=len(data),
            bytes=sum(map(len, data)),
            route=t1 - t0,
            read=t2 - t1,
            serialize=perf_counter() - t2,
        )
        return data
