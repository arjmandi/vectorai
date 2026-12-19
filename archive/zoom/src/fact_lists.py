"""Propose multiple exact objects on a source-property field and bind them to a query."""

import math
from dataclasses import dataclass

import numpy as np

from .fact_answer import Plan
from .fact_codec import RELATIONS
from .fact_labels import title_score
from .fact_read import Request
from .fact_spans import LOG, PEAK, evaluate
from .fact_time import duration, expand, older
from .native import extension
from .two_titles import normalized

COUNTED = (
    "country of origin",
    "country",
    "country of citizenship",
    "place of birth",
    "place of death",
    "occupation",
    "director",
    "producer",
    "performer",
)
NAMES = ("unknown", "same", "word", "number", "earlier", "later", "duration")


@dataclass(frozen=True)
class Field:
    part: Request
    choices: tuple
    prior: object
    plural: bool
    rows: np.ndarray
    n: int

    def choose(self, estimates, dictionary, cut, k=16, frozen=False):
        if not self.choices:
            return ()
        if not 1 <= k <= 16 or len(estimates) != len(self.choices):
            raise ValueError("Check number of proposals")
        if frozen and not self.plural and self.prior:
            return (self.prior,)
        ids = [i for i, row in enumerate(self.rows) if row[0] < k or row[1]]
        ids.sort(key=lambda i: (-estimates[i], i))
        keep = []
        unique = set()
        for i in ids:
            if keep and (not self.plural or estimates[i] < cut):
                break
            quote = self.choices[i]
            name = dictionary.key(self.part.role, quote[3])
            if name in unique:
                continue
            j, a, b, _ = quote
            if any(j == t and max(a, x) < min(b, y) for t, x, y, _ in keep):
                continue
            unique.add(name)
            keep.append(quote)
        return tuple(keep)


def eligible(part, op):
    return op == "number" or (op == "same" and part.role in COUNTED and not part.related)


def candidates(part, table, history, terms, op, k=16):
    if not 1 <= k <= 16:
        raise ValueError("Check reader width")
    plural = eligible(part, op)
    observations = part.facts(history)
    c, raw = table.get(part.h, part.role)
    sequence = extension("fact_order").Phrases(raw, c.line, 30, 1.0)
    n = len(sequence)
    slots = {}
    for i, (logit, a, b) in enumerate(sequence.take(min(k, n))):
        q = c.extract(part.lines, int(a), int(b))
        slots.setdefault(q, (i, float(logit), float(raw[int(a), 0]), float(raw[int(b), 1])))
    best = next(iter(slots.values()))[1] if slots else 0.0
    known = tuple((j, a, b, part.lines[j][a:b]) for j, a, b in observations)
    for quote in known:
        slots.setdefault(quote, (16, best - 80.0, -40.0, -40.0))
    if not slots:
        return Field(part, (), None, plural, np.empty((0, 0), "f"), n)
    lines = evaluate(raw, c.line, len(part.lines))
    total = float(np.logaddexp.reduce(lines[:, LOG])) if n else 0.0
    level = terms.get(part.role, {})
    second = list(slots.values())[1][1] if len(slots) > 1 else best - 80.0
    first = next(iter(slots))
    partner = tuple((t, normalized(" ".join(doc[:2])), history.tags(t)) for t, doc in part.related)
    earlier = history.targets(part.name, part.role)
    personal = history.tags(part.name)
    base = (
        k,
        len(part.lines),
        len(c.ids),
        RELATIONS.index(part.role),
        int(part.named),
        len(part.related),
        part.count,
        part.frequency,
        part.ambiguity,
        NAMES.index(op),
        len(known),
        len(earlier),
        len(personal),
        int(plural),
        min(80.0, best - second),
        best - total,
    )
    records = []
    for quote, (rank, peak, start, end) in slots.items():
        j, a, b, value = quote
        row = part.lines[j]
        lower = value.lower().strip()
        tok = normalized(value)
        linked = max((title_score(t, value) for t, doc, tags in partner), default=0.0)
        mentions = sum(tok in doc for t, doc, tags in partner)
        alias = sum(m for t, doc, tags in partner for v, m in tags if tok == normalized(v))
        matches = sum(value.lower() == text.lower() for t, x, y, text in slots)
        logmass = lines[j, LOG] if np.isfinite(lines[j, LOG]) else total - 80.0
        high = lines[j, PEAK] if np.isfinite(lines[j, PEAK]) else best - 80.0
        same = int(first[0] == j)
        meets = int(same and max(a, first[1]) < min(b, first[2]))
        pref = row[:a].lower().rstrip()
        suf = row[b:].lower().lstrip()
        rec = (
            rank,
            int(quote in known),
            *base,
            peak,
            start,
            end,
            peak - total,
            peak - best,
            peak - second,
            peak - logmass,
            peak - high,
            logmass - total,
            high - best,
            math.exp(min(0.0, peak - total)),
            same,
            meets,
            j,
            len(row),
            a,
            b - a,
            len(row) - b,
            a / len(row),
            b / len(row),
            int(a and row[a - 1].isalnum()),
            int(b < len(row) and row[b].isalnum()),
            int(value[0].isupper()),
            int(value[0].isdigit()),
            int(value[-1].isdigit()),
            int(value[0].isalpha()),
            int(value[-1].isalpha()),
            int(value.isupper()),
            int(value.isnumeric()),
            len(value.split()),
            int(pref.endswith(("-", ",", " and", "/", " or", "&", ";"))),
            int(suf.startswith(("-", ",", "and ", "/", "or ", "&", ";"))),
            int(pref.endswith((" in", " at", " of", " from", " by"))),
            int(pref.endswith("(")),
            int(suf.startswith(")")),
            int(" and " in lower),
            int("," in lower),
            int("-" in lower),
            int(value.lower() in part.name.lower()),
            title_score(part.name, value),
            int(lower in level),
            level.get(lower, 0),
            linked,
            mentions,
            alias,
            matches,
            sum(m for v, m in personal if tok == normalized(v)),
            sum(m for t, m in earlier if tok == normalized(t)),
        )
        records.append(rec)
    return Field(part, tuple(slots), known[0] if known else None, plural, np.array(records, "f"), n)


def operand(frame, parts):
    if duration(frame):
        return "duration"
    return Plan.resolve(frame, parts, [None] * len(parts)).rule


def fields(panel, frame, table, extra, history, terms, k=16):
    parts = expand(frame, Request.from_question(panel, frame))
    op = operand(frame, parts)
    if op == "duration":
        table = extra
    return tuple(candidates(a, table, history, terms, op, k) for a in parts)


def scores(model, groups):
    inputs = [f.rows for group in groups for f in group if f.choices]
    values = (
        model.predict_proba(np.asfortranarray(np.vstack(inputs)), thread_count=2)[:, 1]
        if inputs
        else []
    )
    index = 0
    raw = []
    for group in groups:
        rows = []
        for f in group:
            n = len(f.choices)
            rows.append(values[index : index + n])
            index += n
        raw.append(tuple(rows))
    if index != len(values):
        raise ValueError("Check proposal lengths")
    return raw


def response(frame, parts, selected, dictionary, history):
    quotes = [x[0] if x else None for x in selected]
    if duration(frame):
        return older(parts, quotes, reverse="shorter" in frame.form), "duration"
    plan = Plan.resolve(frame, parts, quotes, history)
    if plan.rule not in ("same", "number"):
        return plan.apply(parts, quotes, dictionary), plan.rule
    a, b = ({dictionary.key(parts[i].role, q[3]) for q in selected[i]} for i in plan.right)
    if not a or not b:
        return "", plan.rule
    match = bool(a & b) if plan.rule == "same" else len(a) >= len(b)
    return plan.binary(match, parts), plan.rule


def deliver(frame, parts, selected, dictionary, history, support=None, union=False, extra=None):
    if len(parts) != len(selected):
        raise ValueError("Wrong number of claims")
    text, rule = response(frame, parts, selected, dictionary, history)
    addresses = []
    triples = []
    needed = set()
    for a, items in zip(parts, selected, strict=True):
        if not items:
            needed.add((a.name, 0))
        for j, x, y, v in items:
            if a.lines[j][x:y] != v:
                raise ValueError("Quotation moved")
            addresses.append((a.name, j, x, y, v))
            triples.append((a.name, a.role, v))
            needed.add((a.name, j))
    chosen = set(support) if support is not None else set()
    if union or support is None:
        chosen.update(needed)
    return text, tuple(addresses), tuple(sorted(chosen)), tuple(triples), rule, extra or {}
