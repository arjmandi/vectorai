"""Question-local summaries, without privileged keys or specialist features."""

from collections import Counter

import numpy as np

from .enumeration import normalize
from .membership import endpoints, solve, vocabulary

LEVELS = ("strict", "center", "wide")
BUDGETS = (
    (0, 1),
    (1, 20),
    (1, 10),
    (3, 20),
    (1, 5),
    (1, 4),
    (1, 3),
    (2, 5),
    (1, 2),
    (3, 4),
    (1, 1),
)
PRIMARY = (1, 5)
LEARN = ("multiple", "text", "surplus")
SIMPLE = ("count", "sum", "intervals", "uncertainty")
METHODS = (*LEARN, *SIMPLE)
MAIN = ("local", "specialist", "count", "intervals", "surplus", "random")


def allocation(n, budget):
    u, v = budget
    if n < 1 or (u, v) not in BUDGETS:
        raise ValueError("Check quota")
    return (n * u + v - 1) // v


def intervals2(s, logz):
    """Probability of at least two intervals. Repeated mentions of one name still count."""
    if (
        s.ndim != 2
        or s.shape[1] != 2
        or not len(s)
        or not np.isfinite(s).all()
        or not np.isfinite(logz)
    ):
        raise ValueError("Check endpoints")
    single = np.logaddexp.reduce(np.logaddexp.accumulate(s[:, 0]) + s[:, 1])
    two = -np.expm1(np.logaddexp(0.0, single) - logz)
    if two < -1e-8 or two > 1:
        raise ArithmeticError("Inconsistent partition")
    return max(0.0, two)


def language(x):
    """A deliberately small ordinary-text control. No document fingerprint or question ID."""
    q = Counter(v.lower() for v in x.question)
    w = Counter(v.lower() for v in x.words)
    common = list((q & w).values())
    ask = "who what which whose when where how name list many some all first last are is were was did does two both and or the of in to for have has do".split()
    cue = "and or include includes including such as other also several first last these two three four one a an the".split()
    return [
        len(x.words),
        len(w),
        len(q),
        len(x.question),
        sum(len(t) for t in x.question),
        sum(1 for t in x.words if t[:1].isupper()),
        sum(t.isdigit() for t in x.words),
        sum(v.endswith("s") for v in q),
        len(common),
        sum(common),
        sum(w[v] for v in q),
        max((w[v] for v in q), default=0),
        *[q[v] for v in ask],
        *[w[v] for v in cue],
        *[sum(t.count(v) for t in x.words) for v in (",", ".", ";", ":", "(", "&", "/", "-")],
    ]


def field(x, raw):
    if len(raw) != len(x.words) or raw.shape[1] != 2:
        raise ValueError("Only frozen endpoint scores")
    s = endpoints(raw, 0.75, 0.0)
    panel = solve(s, vocabulary(x.words), 0.025, 0.25)
    p, e = panel.probabilities("any")
    second = intervals2(s, panel.logz)
    single = max(0.0, 1 - e - second)
    entropy = -sum(v * np.log(v) for v in (e, single, second) if v > 0)
    indices = panel.plan("any").choose(0.55)
    shown = panel.spans[indices]
    names = {normalize(" ".join(x.words[a:b])) for a, b in shown}
    if len(names) != len(indices):
        raise ArithmeticError("Repeated normalized answer")
    top = np.zeros(6)
    top[: min(6, len(p))] = np.sort(p)[::-1][:6]
    size = len(x.words)
    margin = top[0] - e
    simple = np.array([len(names), p.sum(), second, entropy], float)
    spread = np.zeros(6)
    if len(shown):
        shift = shown[:, 1] - shown[:, 0]
        spread[:] = [
            shift.min(),
            shift.max(),
            shift.mean(),
            shift.sum() / size,
            (shown[:, 1].max() - shown[:, 0].min()) / size,
            np.std(shown[:, 0]) / size,
        ]
    other = np.array(
        [
            *simple,
            e,
            panel.logz,
            single,
            *top,
            top[0] - top[1],
            top[1] - top[2],
            margin,
            len(p),
            np.sum(p * (1 - p)),
            np.dot(p, p),
            *spread,
            *[(p >= v).sum() for v in (0.1, 0.25, 0.35, 0.425, 0.55, 0.675, 0.8, 0.9)],
            *np.max(raw, axis=0),
            *np.std(raw, axis=0),
            *np.mean(raw, axis=0),
            *np.sum(raw > 0, axis=0),
        ],
        float,
    )
    return simple, other, names, tuple(sorted((int(a), int(b)) for a, b in shown))


def targets(gold, local):
    hits = len(gold & local) + int(not gold and not local)
    size = max(1, len(local))
    multi = int(len(gold) >= 2)
    specialist = len(gold) * multi
    score = 2 * (specialist - hits) - 0.7 * (max(1, specialist) - size)
    return multi, score


def stable(surface, raw):
    """Use one location for a name across all three displays. The middle answer is unchanged."""
    if len(raw) != 3:
        raise ValueError("Need three levels")
    strict, center, wide = [surface.names(spans) for spans in raw]
    small = {k: v for k, v in center.items() if k in strict}
    large = {**wide, **center}
    return tuple(tuple(sorted(v.values())) for v in (small, center, large))


def protect(surface, opening, selected):
    anchor = surface.names(opening)
    return tuple(tuple(sorted({**surface.names(v), **anchor}.values())) for v in selected)


def audit(surface, levels):
    prior = {}
    for spans in levels:
        table = surface.names(spans)
        if len(spans) != len(table) or any(table.get(k) != v for k, v in prior.items()):
            raise ArithmeticError("A displayed address was lost")
        prior = table
