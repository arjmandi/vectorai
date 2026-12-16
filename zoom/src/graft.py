"""Price the objection to switching from a complete small reader to a richer forecast."""

from dataclasses import dataclass

import numpy as np

from .enumeration import encode as small_encode
from .enumeration import normalize
from .enumeration_addresses import Surface
from .revision_area import LEVELS, MID, Menu
from .revision_inputs import Entry, features, summarize
from .rungs_policy import groups
from .tally_data import encode as large_encode

MAIN = 512
BUDGETS = (350, 400, 500, 625, 750, 875, 1000)
OTHER = (32, 128, 1959)
PREDICT = ("gain", "objection", "signed", "change")
RULES = ("discount", "gain", "signed", "change", "errors", "variance", "gap", "digest")
METHODS = ("small", "old", "calibrated", "fused", "mean", "switch")


def costs(sizes, d):
    if not sizes or any(s < 1 or s > 512 or int(s) != s for s in sizes) or d not in (384, 768):
        raise ValueError("Check sequence lengths and hidden size")
    return 12 * sum((12 * n * d + 2 * n * n) * d for n in sizes)


def work(x):
    def charge(encode, d):
        sizes = tuple(map(len, encode(x).pieces))
        return costs(sizes, d), sum(sizes), len(sizes)

    a, n, k = charge(small_encode, 384)
    b, m, windows = charge(large_encode, 768)
    return a, b, n, m, k, windows


def pair(x, prior, choice, raw):
    """Truncate the larger law only after scoring all the earlier proposals."""
    panel, mix = choice.menu(x, raw)
    post, empty = panel.probabilities(mix)
    surface = Surface.from_request(x)
    locs = surface.convert(panel.spans)
    strings = tuple(map(normalize, surface.decode(locs)))
    ids = {k: i for i, k in enumerate(strings)}
    if len(ids) != len(strings):
        raise ValueError("Duplicate proposals")
    rank = np.argsort(-post, kind="stable")
    inverse = np.argsort(rank)
    initial = prior.menu
    keys = dict.fromkeys(initial.names)
    for i in rank:
        if inverse[i] >= 16 and post[i] < 0.20:
            break
        keys.setdefault(strings[i])
    names = tuple(keys)
    first = {k: j for j, k in enumerate(initial.names)}
    last = np.array([post[ids[k]] if k in ids else 0.0 for k in names])
    start = np.array([initial.mapping.get(k, 0.0) for k in names])
    loc = tuple(
        locs[ids[k]] if k not in first or last[j] > start[j] else initial.addresses[first[k]]
        for j, k in enumerate(names)
    )
    mean = Menu(names, loc, (start + last) / 2, (initial.e + empty) / 2)
    raw_count = panel.mixture()
    summary = np.r_[
        prior.empty,
        summarize(post, empty),
        summarize(mean.p, mean.e),
        mix,
        raw_count,
        np.abs(raw_count - mix).sum(),
        np.clip(panel.logz, -70, 70),
        np.abs(start - last).sum(),
        abs(initial.e - empty),
        len(first.keys() & ids.keys()),
        np.sum((start > MID) != (last > MID)),
    ]
    question = set(normalize(" ".join(x.question)).split())
    rows = []
    for j, k in enumerate(names):
        a, b = loc[j]
        missing = k not in ids
        z = set(k.split())
        left = start[j]
        right = last[j]
        detail = [0] * 5 if missing else [inverse[ids[k]], *panel.conditional[ids[k]]]
        rows.append(
            [
                *summary,
                len(k),
                len(k.split()),
                len(z),
                len(z & question),
                int(z <= question),
                int(any(t.isdigit() for t in k)),
                int(surface.text[a:b][:1].isupper()),
                a / len(surface.text),
                b / len(surface.text),
                (b - a) / len(surface.text),
                int(not missing),
                right,
                *detail,
                int(k in first),
                left,
                *([0] * 13 if k not in first else prior.examples[first[k], -13:]),
                mean.p[j],
                left - right,
                abs(left - right),
                left * right,
                min(left, right),
                max(left, right),
                left - initial.e,
                right - empty,
                mean.p[j] - mean.e,
            ]
        )
    # The feature width includes 41 local columns, including both availability flags.
    values = np.asarray(rows, "f").reshape(len(names), len(summary) + 41)
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(summary)):
        raise ArithmeticError("Invalid pair inputs")
    return Entry(mean, summary.astype("f"), values)


def compare(first, later, gold):
    s, g, change = first.targets(later, gold)
    d = first.value() - later.value(first)
    if d < -1e-10:
        raise ArithmeticError("Infeasible objection")
    return np.array([s, max(0.0, d), g, change])


def tilt(values):
    if (
        values.ndim != 2
        or not len(values)
        or values.shape[1] != 4
        or not np.isfinite(values).all()
        or np.any(values[:, :2] < 0)
    ):
        raise ValueError("Need both forecasts and the observed gain")
    s, d, g, _ = values.sum(0)
    raw = float((s - g) / (s + d)) if s + d else 0.0
    return raw, min(1.0, max(0.0, raw))


def variables(rows, bill):
    a = np.stack([features(r, r.menu) for r in rows])
    return np.column_stack((a, bill, bill[:, 0] / bill[:, 1])).astype("f")


def bids(rows, predicted, alpha):
    if predicted.shape != (len(rows), 4) or not np.isfinite(predicted).all() or not 0 <= alpha <= 1:
        raise ValueError("Check predicted values")
    s, d = predicted[:, :2].clip(min=0).T
    signed, change = predicted[:, 2:].T
    errors, variance, gap = np.stack([r.menu.signals() for r in rows]).T
    return dict(
        discount=(1 - alpha) * s - alpha * d,
        gain=s,
        signed=signed,
        change=change.clip(0, 1),
        errors=errors,
        variance=variance,
        gap=np.clip(1 + gap, 0, 1),
        digest=np.ones(len(s)),
    )


def plans():
    return [(MAIN, budget, rule) for budget in BUDGETS for rule in RULES] + [
        (q, 500, "discount") for q in OTHER
    ]


def key(spec):
    return "%s_%s_%s" % spec


@dataclass(frozen=True)
class Route:
    selected: np.ndarray
    small: int
    extra: int
    full: int
    slack: int
    blocked: int
    active: int

    @property
    def fraction(self):
        return (self.small + self.extra) / self.full


def purchase(bill, rank, bid, size, budget, digest=False):
    """All decisions use the old reader only. Every indivisible window is charged."""
    n = len(rank)
    if (
        n < 1
        or bill.shape[0] != n
        or bill.shape[1] < 2
        or np.any(bill[:, :2] <= 0)
        or not np.issubdtype(bill.dtype, np.integer)
        or not np.array_equal(np.sort(rank), np.arange(n))
        or bid.shape != (n,)
        or not np.isfinite(bid).all()
        or size <= 0
        or not 0 <= budget <= 1000
    ):
        raise ValueError("Check inputs to allocation")
    small, large = bill[:, :2].T
    spent = 0
    slack = 0
    blocked = 0
    selected = np.zeros(n, bool)
    for part in groups(rank, size):
        money = int(large[part].sum()) * budget // 1000 - int(small[part].sum())
        if money < 0:
            raise ValueError("Cannot afford first pass")
        order = part if digest else part[np.argsort(-bid[part] / large[part], kind="stable")]
        for j in order:
            if bid[j] <= 0:
                continue
            if large[j] <= money:
                money -= int(large[j])
                spent += int(large[j])
                selected[j] = True
            else:
                blocked += 1
        slack += money
    if spent != int(large[selected].sum()):
        raise ArithmeticError("Charges disagree")
    return Route(
        selected, int(small.sum()), spent, int(large.sum()), slack, blocked, int(np.sum(bid > 0))
    )


def display(menu):
    return {k: menu.spans(t) for k, t in LEVELS}
