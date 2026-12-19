"""What can another read change? Predict article outcomes before paying for the large model."""

from dataclasses import dataclass
from math import exp, prod

from .two_fast import unanimous
from .two_linear import cues
from .two_roles import ROLES

MARKERS = (
    "born",
    "die",
    "father",
    "mother",
    "direct",
    "film",
    "spouse",
    "wife",
    "wrote",
    " by ",
    "national",
    "country",
    "located",
    "raised",
    " in ",
    " on ",
    "married",
    "the ",
)


@dataclass(frozen=True)
class Quote:
    name: str
    picked: tuple
    margin: float
    lines: int
    cost: int
    inputs: int
    seen: bool
    features: tuple
    logits: tuple


def estimate(t, rows, cue, k, learner, entries, features):
    n = len(rows)
    role = cue[0]
    if n == 0:
        raise ValueError("Empty article")
    observed = unanimous(entries, t, rows, role) if entries is not None and n > 1 else ()
    selected = (0,) if n == 1 else observed
    inputs = 0
    logits = ()
    if selected:
        margin = 1e4
        if features:
            p, level, r2 = 1.0, 0.0, 0.0
    else:
        logits = learner.values(rows, cue)
        order = sorted(range(n), key=logits.__getitem__, reverse=True)
        selected = (order[0],)
        inputs = n
        margin = logits[order[0]] - logits[order[1]]
        if features:
            level = logits[order[0]]
            r2 = logits[order[1]]
            p = 1.0 / sum(exp(s - level) for s in logits)
    f = ()
    if features:
        j = selected[0]
        text = rows[j].lower()
        f = (
            k,
            role,
            n,
            len(t),
            len(selected),
            bool(observed),
            margin,
            p,
            level,
            r2,
            j,
            j / n,
            len(text),
            sum(map(len, rows)),
            text.count("("),
            text.count(")"),
            text.count(","),
            sum(c.isdigit() for c in text),
            len(cue[2]),
            sum(name.lower() in text for name in cue[2]),
            *(role == r for r in range(len(ROLES))),
            *(a in text for a in MARKERS),
        )
    # One unit per candidate line plus a budget for article-specific setup.
    return Quote(t, selected, margin, n, 3 + n, inputs, bool(observed), f, tuple(logits))


def offers(question, titles, texts, learner, records, features):
    if not len(titles) == len(texts) or len(titles) not in (2, 4):
        raise ValueError("Require one or two links or a comparison")
    return [
        estimate(t, rows, cue, len(titles), learner, records, features)
        for t, rows, cue in zip(titles, texts, cues(question, titles), strict=True)
    ]


def ticket(fast, helped, hurt):
    p = max(0.0, min(1.0, 1.0 - fast))
    return p, max(0.0, min(1.0, p + helped - hurt))


def choose(offers, rates, fee, setup, mode="joint"):
    """Maximize predicted utility minus cost over all available upgrades, including none."""
    if len(offers) != len(rates) or not 1 <= len(offers) <= 4 or fee < 0 or setup < 0:
        raise ValueError("Check objective")
    if mode not in ("joint", "gain", "risk", "whole"):
        raise ValueError("Unknown selector")
    n = len(offers)
    old = prod(a for a, _ in rates)
    best = (0.0, 0, 0)
    for code in range(1, 1 << n):
        if mode == "whole" and code != (1 << n) - 1:
            continue
        moved = [i for i in range(n) if code >> i & 1]
        if mode == "risk":
            delta = sum(1 - rates[i][0] for i in moved)
        elif mode == "gain":
            delta = sum(rates[i][1] - rates[i][0] for i in moved)
        else:
            delta = prod(pair[(code >> i) & 1] for i, pair in enumerate(rates)) - old
        cost = setup + sum(offers[i].cost for i in moved)
        best = max(best, (delta - fee * cost, -cost, -code))
    return tuple(i for i in range(n) if (-best[2] >> i) & 1)
