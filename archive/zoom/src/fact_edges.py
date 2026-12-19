"""Route a templated question through explicit names and references in the supplied text."""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rapidfuzz import fuzz

from .fact_codec import RELATIONS
from .fact_queries import TRANSLATE
from .two_edges import Path, decide, transition_rows
from .two_reader import infer
from .two_titles import PARENS, STOP, Network, normalized

ROLE = {v: k for k, v in TRANSLATE.items()}
ROLE.update({"father": "parent_m", "date of birth": "born_time"})
PLACE = re.compile(r"(?:\bin|\bnear|\bat|\bfrom)\s+[A-Z]")
YEAR = re.compile(r"(?<!\d)[1-2][0-9]{3}(?!\d)")
FIRST = re.compile(r"(?i)\b(?:is|was|were|are|has|had|known|also|served)\b|\(")
PHRASE = re.compile(r"\b(?:[A-Z][\w.'’\-]*)(?: (?:[A-Z][\w.'’\-]*|da|von|of|the|de|van|der))*")


@lru_cache(maxsize=16384)
def intro(lines):
    body = " ".join(lines)
    text = normalized(body)
    phrase = FIRST.split(body, 1)[0][:80].strip(" -,.\"'")
    return (
        text,
        normalized(phrase),
        frozenset(text.split()),
        len(PLACE.findall(body)),
        YEAR.findall(body),
        body,
    )


@lru_cache(maxsize=32768)
def atom(name):
    t = PARENS.sub("", name).strip()
    z = normalized(t)
    return z, frozenset(z.split()) - STOP


def spelling(source, other, alias, aliases):
    flat = source.replace(" ", "")
    words = alias.strip().split()
    variants = [(int(w in source), n) for s, n in aliases if (w := normalized(s)).strip()]
    if not variants:
        freq = hits = 0
    else:
        freq = sum(n for _, n in variants)
        hits = sum(n * h for h, n in variants)
    return [
        int(alias in source),
        int(alias.strip().replace(" ", "") in flat),
        int(bool(other.strip()) and other in source),
        int(alias in other),
        sum(1 for w in words if " " + w + " " in source),
        int(bool(freq)),
        freq,
        hits,
        hits / max(1, freq),
        int(hits > 0),
    ]


def visible_link(t, lines, role, registry):
    records = registry.answers.get(t)
    if not records:
        return 0
    fields = records.get("".join("".join(lines).split()))
    return 0 if fields is None else 1 + (role in fields)


def pathway(net, i, j, frame, history):
    a = net.names[i]
    t = net.names[j]
    s, _, v, _, years, raw = intro(tuple(net.sentences[i]))
    u, first, w, loc, dates, full = intro(tuple(net.sentences[j]))
    left, left_words = atom(a)
    right, right_words = atom(t)
    aliases = history.tags(t)
    known = history.targets(a, frame.left)
    size = next((v for h, v in known if t == h), 0)
    words = v & w
    content = words - STOP
    marks = right_words & v
    hi = [
        n
        for n in range(1, min(6, len(first.split())) + 1)
        if " " + " ".join(first.split()[:n]) + " " in s
    ]
    first_words = set(first.split()) - STOP
    common = content & first_words
    form = next((x for x in raw.split() if len(x) > 1), "")
    common_name = sorted(PHRASE.findall(full[:160]), key=lambda t: -len(t))[:4]
    strength = max([len(q) for q in common_name if len(q) > 1 and q.lower() in raw.lower()] + [0])
    year = int(years[0]) if years else 0
    day = int(dates[0]) if dates else 0
    job = ROLE.get(frame.left, "misc")
    return [
        *spelling(s, first, right, aliases),
        *spelling(u, normalized(form), left, history.tags(a)),
        len(known),
        size,
        int(size > 0),
        size / max(1, sum(n for _, n in known)),
        int(visible_link(t, net.sentences[j], frame.right, history) == 2),
        visible_link(t, net.sentences[j], frame.right, history),
        len(aliases),
        len(first_words),
        len(common),
        sum(map(len, common)),
        len(content),
        sum(map(len, content)),
        len(marks),
        sum(map(len, marks)),
        len(marks - left_words),
        len(marks) / max(1, len(right_words)),
        max(hi, default=0),
        strength,
        int(left not in u),
        int(bool(marks - left_words)),
        len(left_words & w),
        len(left_words & right_words),
        len(dates),
        len(years),
        loc,
        year - day if year * day else 500,
        day,
        year,
        len(full),
        len(raw),
        len(net.sentences[j]),
        len(first),
        fuzz.partial_ratio(first[:65], s) if first.strip() else 0.0,
        fuzz.partial_ratio(right, s),
        fuzz.partial_ratio(left, u),
        int(right in s and left not in u),
        int(bool(aliases) and any(k.lower() in raw.lower() for k, n in aliases)),
        int(any(t == r for r, n in history.targets(a, frame.left))),
        RELATIONS.index(frame.left),
        RELATIONS.index(frame.right),
        int(job == "director"),
        int(len(frame.named) == 2),
    ]


@dataclass
class Assignment:
    path: Path
    raw: np.ndarray
    membership: np.ndarray
    cues: np.ndarray
    links: np.ndarray

    def features(self, y, z):
        eyes = self.cues
        scores = y[list(self.path.rest)]
        k = len(scores)
        r = len(self.path.roots)
        first = np.column_stack((eyes, np.tile(scores, r), z))
        block = first.reshape(r, k, -1)
        peers = block.max(1, keepdims=True)
        other = block[::-1] if r > 1 else np.zeros_like(block)
        diff = (block - other).reshape(len(first), -1)
        return np.column_stack(
            (first, (block - peers).reshape(len(first), -1), diff, self.links)
        ).astype("f")


def inputs(q, frame, history):
    net = Network(q)
    roots = tuple(net.names.index(t) for t in frame.named)
    rest = tuple(i for i in range(net.n) if i not in roots)
    role = ROLE.get(frame.left, "misc")
    path = Path(roots, rest, role)
    x = net.features()
    z = np.vstack([transition_rows(net, i, role, rest) for i in roots])
    c = np.array([pathway(net, i, j, frame, history) for i in roots for j in rest], "f")
    return Assignment(path, x, z, c, z)


def plans(model, rows):
    raw = infer(model.learned["title"], [v.raw for v in rows])
    trans = infer(model.learned["link"], [v.membership for v in rows])
    return [(v.features(y, z), y, z) for v, y, z in zip(rows, raw, trans, strict=True)]


def dispatch(path, scores, raw, trans, policy):
    if policy == "prior":
        return decide(path, trans, raw, 0)
    if policy == "link":
        return decide(path, trans, raw, 0.75)
    if policy == "transition":
        return decide(path, trans, raw, 1.0)
    if policy == "stack":
        return decide(path, scores, raw, 1.0)
    if policy == "separate":
        return decide(path, scores, raw, 1.0, "separate")
    if policy == "marginal":
        return decide(path, scores, raw, 1.0, "marginal")
    if policy == "average":
        return decide(path, 0.6 * scores + 0.4 * trans, raw, 0.90)
    raise ValueError(policy)
