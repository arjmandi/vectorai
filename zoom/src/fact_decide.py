"""Operational evidence contracts after selecting articles, before seeing any references."""

from dataclasses import dataclass

import numpy as np

from .fact_answer import Plan, statements
from .fact_read import Location, Request
from .fact_spans import PEAK
from .two_reader import infer, select_positions


@dataclass(frozen=True)
class Evidence:
    parts: tuple
    store: tuple
    locations: dict

    @classmethod
    def create(cls, panel, frame, history, fields):
        parts = tuple(Request.from_question(panel, frame))
        archive = []
        for a in parts:
            found = a.facts(history)
            if found:
                j, x, y = found[0]
                archive.append((j, x, y, a.lines[j][x:y]))
            else:
                archive.append(None)
        raw = {k: tuple(Location.fetch(level, a) for a in parts) for k, level in fields.items()}
        return cls(parts, tuple(archive), raw)

    def peak(self, method, prior=True, rule="peak"):
        return tuple(
            stored if prior and stored else f.top(rule)
            for stored, f in zip(self.store, self.locations[method], strict=True)
        )

    def select(self, method, scores, contract, cut=1.0, prior=True):
        """Use an independently calibrated set and preserve the declared answer relationship."""
        if contract not in ("independent", "anchor", "expand", "quote"):
            raise ValueError(contract)
        quotes = self.peak(method, prior)
        picked = []
        for part, v, slot in zip(self.parts, scores, quotes, strict=True):
            if len(v) != len(part.lines):
                raise ValueError("Check score count")
            chosen = set(select_positions(v, cut))
            if contract == "quote":
                chosen = {slot[0]} if slot else chosen
            if contract == "expand" and slot:
                chosen.add(slot[0])
            picked.append(chosen)
        if contract == "anchor":
            quotes = []
            for chosen, f, stored in zip(picked, self.locations[method], self.store, strict=True):
                if prior and stored and stored[0] in chosen:
                    quotes.append(stored)
                    continue
                # If two sentences have support, pick the strongest available phrase in their union.
                j = max(chosen, key=lambda j: (f.scores[j, PEAK], -j))
                quotes.append(f.phrase(j))
        return tuple(quotes), frozenset(
            (a.name, j) for a, s in zip(self.parts, picked, strict=True) for j in s
        )

    def citations(self, quotes):
        return tuple((a.name, *slot) for a, slot in zip(self.parts, quotes, strict=True) if slot)

    def respond(self, frame, quotes, picked, dictionary, history):
        plan = Plan.resolve(frame, self.parts, quotes, history)
        text = plan.apply(self.parts, quotes, dictionary)
        evidence = statements(self.parts, quotes, dictionary)
        return (text, self.citations(quotes), tuple(sorted(picked)), evidence, plan.rule)


def marks(reader, panels, sections, history, vocab, models, columns):
    """For each requested scorer generate precisely its columns from the same nominated titles."""
    jobs, _, _, inputs = reader.review(panels, [p.run("full", 0) for p in panels], record=True)
    layout = [(i, j) for i, j, cue in jobs]
    sequences = [len(v.parts) for v in sections]
    limit = np.cumsum([0, *sequences])
    if len(jobs) != limit[-1] or layout != [
        (i, j) for i, e in enumerate(sections) for j in range(len(e.parts))
    ]:
        raise ArithmeticError("Wrong number of scores")
    cached = {}
    if any(name != "combo" for name in models):
        common = [
            np.column_stack((x, sections[i].parts[j].structure(history)))
            for x, (i, j) in zip(inputs, layout, strict=True)
        ]
    else:
        common = []
    result = {}
    for name, m in models.items():
        if name == "combo":
            fields = inputs
        elif not columns[name]:
            fields = common
        else:
            for k in columns[name]:
                if k not in cached:
                    cached[k] = [sections[i].locations[k][j].design(vocab) for i, j in layout]
            fields = [
                np.column_stack([x] + [cached[k][idx] for k in columns[name]])
                for idx, x in enumerate(common)
            ]
        raw = infer(m, fields)
        result[name] = [tuple(raw[a:b]) for a, b in zip(limit[:-1], limit[1:], strict=True)]
    return result
