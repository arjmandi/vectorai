"""Transfer a one-bridge transition to questions with two simultaneous bridges."""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .two_roles import ROLES, linked, template
from .two_titles import STOP

DATE = re.compile(r"(?:^| )([1-2][0-9]{3})(?= )")
JOB = (
    "director",
    "directed",
    "film director",
    "film maker",
    "filmmaker",
    "writer",
    "producer",
    "actor",
    "actress",
    "starring",
    "editor",
    "politician",
    "artist",
    "career",
    "composer",
    "musician",
    "music",
    "singer",
    "band",
    "filmed",
    "known",
    "born",
    "wrote",
    "performed",
    "novelist",
    "was a",
    "is a",
    "he",
    "she",
    "him",
    "his",
    "her",
    "son",
    "daughter",
    "mother",
    "father",
    "wife",
    "husband",
    "married",
    "king",
    "queen",
    "emperor",
    "prince",
    "princess",
    "duke",
    "duchess",
    "lord",
    "lady",
    "countess",
)
TRIGGERS = {
    "director": ("directed by", "directed", "director", "film by", "made by"),
    "parent_m": ("son of", "daughter of", "father", "parents", "born to"),
    "parent_f": ("son of", "daughter of", "mother", "parents", "born to"),
    "partner": ("married", "wife", "husband", "spouse", "wedding"),
    "performer": ("song by", "recorded by", "performed by", "sung by", "band"),
    "music": ("music", "composed", "composer", "songwriter", "score"),
    "produced": ("produced by", "producer", "co produced", "production"),
    "writer": ("written by", "author", "based on", "novel by"),
}


@lru_cache(maxsize=24000)
def bio(text):
    date = DATE.search(text)
    flags = tuple(1 if " " + n + " " in text else 0 for n in JOB)
    return int(date.group(1)) if date else -1, flags


def positions(root, other, target):
    words = target.main.strip().split()
    first = root.find(target.main)
    candidates = []
    matches = set()
    for i, t in enumerate(words):
        if len(t) == 1 or t in STOP:
            continue
        j = root.find(" " + t + " ")
        if j >= 0:
            candidates.append((j, i))
            matches.add(t)
    h = target.head
    prefix = " " + " ".join(words[:2]) + " " if words else ""
    start = root.find(prefix) if prefix else -1
    stem = h if len(h) >= 3 and h not in STOP else ""
    hint = root.find(" " + stem + " ") if stem else -1
    # Compare against a spelling used at the beginning of the biography.
    common = set(root.split()) & set(other.split()[:14]) - STOP
    if first >= 0:
        place = first
    elif start >= 0:
        place = start
    elif hint >= 0:
        place = hint
    elif candidates:
        place = min(candidates)[0]
    else:
        place = -1
    return place, [
        first,
        start,
        hint,
        len(matches),
        len(common),
        sum(map(len, matches)),
        sum(map(len, common)),
        sum(len(w) >= 5 for w in common),
        max(map(len, common), default=0),
        min((i for j, i in candidates), default=-1),
        min((j for j, i in candidates), default=-1),
        max((j for j, i in candidates), default=-1),
    ]


def relation(net, root, target, role):
    text = net.body[root].text
    other = net.body[target].text
    place, features = positions(text, other, net.labels[target])
    syear, _ = bio(text)
    year, flags = bio(other)
    before = text[:place] + " " if place >= 0 else ""
    after = text[place:] if place >= 0 else ""
    gaps = []
    for cue in TRIGGERS.get(role, ("by", "of", "in")):
        j = before.rfind(" " + cue + " ")
        if j >= 0:
            gaps.append(len(before) - j - len(cue) - 2)
    extra = [
        place,
        place / len(text),
        min(gaps, default=-1),
        int(0 in gaps),
        len(gaps),
        *(int(k in before[-60:]) for k in (" by ", " direct", " music", " and ", " his ", " her ")),
        *(
            int(k in before)
            for k in (" star", " cast ", " act", " married ", " son ", " daughter ")
        ),
        *(int(k in after[:60]) for k in (" director", " and ", " married ", " from ")),
        int(before.endswith(" by ")),
        int(before.endswith(" of ")),
        int(before.endswith(" and ")),
        int("film" in other),
        int("direct" in other),
        year,
        syear,
        year - syear if min(year, syear) > 0 else 0,
        len(other),
        len(text),
        len(net.sentences[target]),
        len(net.body[root].rich & net.body[target].rich),
        len(net.body[target].rich & net.query.rich),
        net.anchor_score[target],
        net.incoming[target],
        net.adjacency[target].sum(),
    ]
    return [
        *net.links[root, target],
        *net.links[target, root],
        *features,
        *extra,
        *flags,
        ROLES.index(role),
        *(int(role == t) for t in TRIGGERS),
    ]


def transition_rows(v, root, role, candidates):
    if not candidates or root in candidates:
        raise ValueError("Check transition")
    a = np.asarray([relation(v, root, j, role) for j in candidates], "f")
    signal = a[:, [0, 4, 5, 11, 22, 23, 24, 25, 26, 27, 28, 29, 30, 34, 36, 37]]
    return np.column_stack(
        (
            a,
            signal - signal.max(0),
            signal - signal.min(0),
            np.broadcast_to(signal.sum(0), signal.shape),
        )
    )


@dataclass(frozen=True)
class Path:
    roots: tuple
    rest: tuple
    role: str

    def features(self, net):
        return np.vstack([transition_rows(net, i, self.role, self.rest) for i in self.roots])


def count(v, count_score):
    text = v.query.text
    return (
        2
        if " more directors " in text or " more producers " in text
        else (4 if count_score > 0 else 2)
    )


def proposal(net, scores, k, gate=np.inf):
    """Choose one or two sources with only the question, context and first-pass scores."""
    if k not in (2, 4) or k > net.n:
        return None
    ids = np.argsort(-scores, kind="stable")
    if k == net.n or scores[ids[k - 1]] - scores[ids[k]] > gate:
        return None
    marked = tuple(i for i in ids[:k] if net.explicit[i])
    h = k // 2
    if len(marked) != h:
        return None
    cue, _ = linked(template(net.row.question, [net.names[i] for i in marked]))
    if cue is None:
        return None
    rest = tuple(i for i in range(net.n) if i not in marked)
    return Path(marked, rest, cue)


def log_partition(x):
    delta = np.max(x, axis=1, keepdims=True)
    return np.log(np.exp(x - delta).sum(1, keepdims=True)) + delta


def decide(path, edge, prior, weight=0.75, method="matching"):
    """Modes of the conditional absorption law and the two marginal controls."""
    roots, rest = path.roots, path.rest
    h, n = len(roots), len(rest)
    if h not in (1, 2) or n < h or len(set(roots + rest)) != h + n:
        raise ValueError("Check path")
    a = np.asarray(edge, float).reshape(h, n)
    if not 0 <= weight <= 1 or not np.isfinite(a).all() or not np.isfinite(prior).all():
        raise ValueError("Check rates")
    x = weight * a + (1 - weight) * np.asarray(prior)[list(rest)]
    if h == 1:
        selected = (int(x[0].argmax()),)
    elif method == "separate":
        usage = np.exp(x - log_partition(x)).sum(0)
        selected = np.argsort(-usage, kind="stable")[:h]
    else:
        both = x[0, :, None] + x[1, None, :]
        law = np.logaddexp(both, both.T)
        np.fill_diagonal(law, -np.inf)
        if method == "marginal":
            usage = np.logaddexp.reduce(law, axis=1)
            selected = np.argsort(-usage, kind="stable")[:h]
        elif method == "matching":
            selected = divmod(int(law.argmax()), n)
        else:
            raise ValueError(method)
    return roots + tuple(rest[j] for j in selected)
