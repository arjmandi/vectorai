"""Features visible to the first reader and to an optional, more expensive combination."""

from dataclasses import dataclass

import numpy as np

from .enumeration import normalize
from .enumeration_addresses import Surface
from .membership import endpoints, solve, vocabulary
from .referral import intervals2, language
from .revision_area import HIGH, LOW, MID, Menu

ARMS = ("ends", "chain", "bio")
NULLS = (1.0, 0.5, 2.0)


@dataclass
class Proposal:
    menu: Menu
    global_scores: list
    details: dict


def summarize(p, e):
    top = np.zeros(6)
    top[: min(6, len(p))] = np.sort(p)[::-1][:6]
    return [
        len(p),
        float(e),
        p.sum(),
        p @ (1 - p),
        *top,
        top[0] - e,
        top[0] - top[1],
        top[1] - top[2],
        *[(p >= v).sum() for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9)],
    ]


def propose(x, surface, vocab, raw, null):
    if len(raw) != len(x.words):
        raise ValueError("Check endpoint dimensions")
    s = endpoints(raw, 0.75, 0.0)
    panel = solve(s, vocab, 0.025, 0.25)
    p, e = panel.probabilities("any", null)
    addr = surface.convert(panel.spans)
    names = tuple(map(normalize, surface.decode(addr)))
    menu = Menu(names, addr, p, e)
    other = intervals2(s, panel.logz)
    other /= null * panel.empty - np.expm1(-panel.logz)
    summary = [
        *summarize(p, e),
        other,
        panel.logz,
        panel.empty,
        *np.max(s, axis=0),
        *np.std(s, axis=0),
        *np.mean(s, axis=0),
    ]
    details = {}
    score_rank = np.argsort(np.argsort(-p, kind="stable"))
    for j, key in enumerate(names):
        a, b = panel.spans[j]
        details[key] = [
            1,
            p[j],
            *panel.table[j, :5],
            score_rank[j],
            p[j] - e,
            p[j] - p.max(),
            s[a, 0],
            s[b - 1, 1],
            s[a, 0] + s[b - 1, 1],
        ]
    return Proposal(menu, summary, details)


@dataclass
class Entry:
    menu: Menu
    empty: np.ndarray
    examples: np.ndarray


def entry(x, scores):
    """Assemble by name. A single input builds the local variables without any paid results."""
    d = len(scores)
    if d not in (1, 3):
        raise ValueError("Use one or three readers")
    surface, vocab = Surface.from_request(x), vocabulary(x.words)
    props = [propose(x, surface, vocab, raw, NULLS[i]) for i, raw in enumerate(scores)]
    choices = {}
    summary = language(x)
    for i, prop in enumerate(props):
        summary.extend(prop.global_scores)
        m = prop.menu
        for key, prob, loc in zip(m.names, m.p, m.addresses, strict=True):
            rank = (-prob, i, loc)
            if key not in choices or rank < choices[key]:
                choices[key] = rank
    names = tuple(choices)
    addresses = tuple(choices[k][2] for k in names)
    p = np.asarray([[r.menu.mapping.get(k, 0.0) for k in names] for r in props])
    e = np.asarray([r.menu.e for r in props])
    mean = Menu(names, addresses, p.mean(0), float(e.mean()))
    if d > 1:
        summary.extend(summarize(mean.p, mean.e))
        for i in range(d):
            for j in range(i):
                a, b = props[i].menu, props[j].menu
                summary.extend(
                    [
                        np.abs(p[i] - p[j]).sum(),
                        np.abs(e[i] - e[j]),
                        len(a.mapping.keys() & b.mapping.keys()),
                        len(a.decision(MID) ^ b.decision(MID)),
                    ]
                )
    ex = []
    query = set(normalize(" ".join(x.question)).split())
    for i, key in enumerate(names):
        a, b = addresses[i]
        t = surface.text[a:b]
        words = set(key.split())
        v = p[:, i]
        selected = [
            *summary,
            len(key),
            len(key.split()),
            len(words),
            len(t),
            a / len(surface.text),
            b / len(surface.text),
            (b - a) / len(surface.text),
            int(key == ""),
            int(t[:1].isupper()),
            int(t.isupper()),
            int(any(c.isdigit() for c in key)),
            len(words & query),
            len(words - query),
            len(query - words),
            int(words <= query),
            v.min(),
            v.max(),
            v.mean(),
            v.std(),
            (v > 0).sum(),
            (v > MID).sum(),
            v.mean() - mean.e,
        ]
        for r in props:
            selected.extend(r.details.get(key, [0] * 13))
        ex.append(selected)
    a = np.asarray(summary, "f")
    b = np.asarray(ex, "f").reshape(len(names), len(a) + 22 + 13 * d)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ArithmeticError("Invalid features")
    return Entry(mean, a, b)


def features(entry, menu):
    if entry.menu.names != menu.names:
        raise ValueError("Different local candidates")
    p = menu.p
    s = menu.signals()
    values = [
        *entry.empty,
        *summarize(p, menu.e),
        s[0],
        s[1],
        max(-2, s[2]),
        menu.value(),
        menu.exposure.silence,
        menu.exposure.returned,
        np.abs(p - entry.menu.p).sum(),
        menu.e - entry.menu.e,
        *[len(menu.shown(t)) for t in (LOW, MID, HIGH)],
        *[np.abs(p - t).min(initial=1.0) for t in (LOW, MID, HIGH)],
    ]
    if not np.isfinite(values).all():
        raise ArithmeticError("Invalid gate input")
    return np.asarray(values, "f")


@dataclass
class Design:
    raw: list
    empty: np.ndarray
    examples: np.ndarray
    ptr: np.ndarray
    owner: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        if not rows:
            raise ValueError("Empty feature table")
        raw = [r.menu for r in rows]
        empty = np.stack([r.empty for r in rows])
        examples = np.concatenate([r.examples for r in rows], axis=0)
        ptr = np.cumsum([0, *[len(r.menu.names) for r in rows]])
        owner = np.repeat(np.arange(len(rows)), np.diff(ptr))
        if ptr[-1] != len(examples):
            raise ValueError("Missing candidates")
        return cls(raw, empty, examples, ptr, owner)

    def inputs(self, ids):
        return self.empty[ids], self.examples[ids[self.owner]]

    def labels(self, gold):
        if len(gold) != len(self.raw):
            raise ValueError("Missing references")
        out = np.asarray([not g for g in gold], int)
        tag = np.asarray(
            [name in g for m, g in zip(self.raw, gold, strict=True) for name in m.names], int
        )
        return out, tag

    def assign(self, empty, positives, ids):
        n = np.sum(ids)
        if empty.shape != (n,) or positives.shape != (ids[self.owner].sum(),):
            raise ValueError("Mismatched output scores")
        j = 0
        out = {}
        for i, e in zip(np.flatnonzero(ids), empty, strict=True):
            m = self.raw[i]
            k = j + len(m.names)
            out[i] = Menu(m.names, m.addresses, positives[j:k], e)
            j = k
        return out
