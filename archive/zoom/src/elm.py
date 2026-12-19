"""Choose active positions in a fresh question. No article text or labels here."""

from dataclasses import dataclass

import numpy as np

from .vantage_data import require
from .velocity_apply import QWEN

RANK = ("influence", "structure", "tail", "uniform", "cross", "single")
NUMERIC = (RANK[0], *RANK[-2:])
STOPS = (8, 12, 15, 20, 24)
WIDTHS = (12, 24)
MODES = ("omit", "freeze")
REFERENCE = "vote28"
BASES = ("tile", "vote20", "vote24", REFERENCE, "change28", "raw28")
INSTRUCTION = (
    16141,
    279,
    3405,
    1667,
    279,
    21085,
    13,
    3411,
    1101,
    279,
    6524,
    362,
    11,
    425,
    11,
    356,
    476,
    422,
    13,
    151645,
    198,
    151644,
    77091,
    198,
)


@dataclass(frozen=True)
class Branch:
    rank: str
    start: int
    width: int
    mode: str

    def __post_init__(self):
        require(
            self.rank in RANK
            and self.start in STOPS
            and self.width in WIDTHS
            and self.mode in MODES
        )

    @property
    def name(self):
        return f"{self.rank}_{self.start}_{self.width}_{self.mode}"

    @property
    def taps(self):
        if self.rank not in NUMERIC:
            return ()
        if self.rank == "single":
            return (self.start,)
        return tuple(range(self.start - 3, self.start + 1))

    @classmethod
    def parse(cls, s):
        r, d, w, m = s.split("_")
        t = cls(r, int(d), int(w), m)
        require(t.name == s)
        return t


def screen():
    return [Branch(r, d, w, mode) for r in RANK for d in STOPS for w in WIDTHS for mode in MODES]


def marks(ids):
    n = len(ids)
    require(
        tuple(ids[-24:]) == INSTRUCTION and tuple(ids[:2]) == (14582, 25),
        "Unexpected prompt template",
    )
    cuts = [0]
    for j in range(32, 36):
        options = [i for i in range(1, n - 24) if ids[i] == j and ids[i + 1] == 13]
        require(len(options) == 1, "Ambiguous choice boundary")
        cuts.append(options[0])
    cuts.extend((n - 24, n))
    require(
        min(b - a for a, b in zip(cuts[:-1], cuts[1:], strict=True)) >= 4,
        "Too few tokens in a span",
    )
    return cuts


def choose(rule, ids, score=None):
    """The final position always survives. All tie handling uses original coordinates."""
    n, w = len(ids), rule.width
    require(w <= n and (score is not None) == (rule.rank in NUMERIC))
    if rule.rank == "structure":
        z = np.concatenate([np.arange(k - w // 6, k) for k in marks(ids)[1:]])
    elif rule.rank == "tail":
        z = np.arange(n - w, n)
    elif rule.rank == "uniform":
        z = np.arange(1, w + 1) * n // w - 1
    else:
        require(score.shape == (n,) and np.isfinite(score).all() and np.min(score) >= 0)
        if rule.rank != "influence":
            score = np.convolve(score, np.ones(7) / 7, "same")
        z = np.r_[np.sort(np.argsort(-score[:-1], kind="stable")[: w - 1]), n - 1]
    require(z.shape == (w,) and 0 <= z[0] and z[-1] == n - 1 and np.all(np.diff(z) > 0))
    return z.tolist()


def select_positions(rule, tails, by_layer):
    if rule.taps:
        values = np.stack([by_layer[d][int(rule.rank == "influence")] for d in rule.taps])
        require(values.shape == (len(rule.taps), sum(map(len, tails))))
        scores = values.sum(0) if rule.rank == "influence" else values.max(0)
        pieces = np.split(scores, np.cumsum(list(map(len, tails)))[:-1])
    else:
        pieces = [None] * len(tails)
    return [choose(rule, t, s) for t, s in zip(tails, pieces, strict=True)]


def reached(name):
    if name == "tile":
        return 36
    if name in BASES:
        return int(name[-2:])
    Branch.parse(name)
    return 28


def bill(name, prefix, lengths, head=0, net=QWEN):
    """Principal MACs for this group's rectangular calculation. Skip pointwise reductions."""
    require(prefix > 0 and lengths and min(lengths) > 0 and head >= 0)
    n, m = sum(lengths), len(lengths)
    d = reached(name)
    start = d
    active = n
    key = n
    probes = 0
    if name not in BASES:
        rule = Branch.parse(name)
        require(min(lengths) >= rule.width)
        start = rule.start
        active = rule.width * m
        key = n if rule.mode == "freeze" else active
        # Probe QK^T and, for the derivative, probability V and output V_suffix^T.
        count = len(rule.taps) * 8 * m * net.q * net.head
        probes = count * (prefix + n + int(rule.rank == "influence") * (prefix + 2 * n))
    updates = start * n + (d - start) * active
    fresh = (d - start) * (key - active) * net.write
    pairs = start * n * (prefix + n) + (d - start) * active * (prefix + key)
    total = updates * net.dense + fresh + net.pair * pairs + probes + head * m
    return dict(
        blocks=updates, extra_kv=fresh, pairs=pairs, probes=probes, head=head * m, macs=total
    )


def slot(r):
    return screen().index(Branch.parse(r["method"]))


def qualify(r, ref):
    require(
        r["n"] == ref["n"] and r["difficult"] == ref["difficult"] and 0 < r["difficult"] <= r["n"]
    )
    from fractions import Fraction

    return max(
        Fraction(0),
        Fraction(ref["correct"] - r["correct"], r["n"]) - Fraction(1, 100),
        Fraction(ref["hard"] - r["hard"], r["difficult"]) - Fraction(1, 100),
    )


def finalists(rows, first):
    """One or two candidates per family. No dependence on ordering of the input rows."""
    by = {r["method"]: r for r in rows}
    require(len(by) == len(rows) and REFERENCE in by)
    ref = by[REFERENCE]
    charge = "blocks" if first else "macs"
    result = []
    for key in RANK:
        pool = [r for name, r in by.items() if name not in BASES and Branch.parse(name).rank == key]
        require(len(pool) == (20 if first else 2))
        a = min(
            pool, key=lambda r: (qualify(r, ref), r[charge], -r["correct"], -r["hard"], slot(r))
        )
        result.append(a["method"])
        if first:
            pool.remove(a)
            b = min(pool, key=lambda r: (-r["correct"], -r["hard"], r[charge], slot(r)))
            result.append(b["method"])
    return result


def board(chosen):
    require(len(chosen) == len(RANK) and tuple(Branch.parse(x).rank for x in chosen) == RANK)
    b = Branch.parse(chosen[0])
    same = [Branch(r, b.start, b.width, b.mode).name for r in RANK]
    return list(dict.fromkeys([*BASES, *chosen, *same])), same
