"""A frozen set of location forecasts, direct competitors and nested quotations."""

from dataclasses import dataclass

import numpy as np

from .guten import WIDTHS, center, check, nested
from .guten_bank import CANDIDATES, restrict
from .guten_direct import common, values
from .guten_estimate import choice
from .guten_features import PREFIXES
from .guten_windows import QUANTUM, ROWS, fixed, solve

SCORES = ("blend", "middle", "rank", "center", "mix")
PLAIN = (*SCORES, "first", "raw_raw", "raw_margin", "raw_cross", "raw_modern")
FORMS = ("clause", "wide", "sharp", "tight", "point", "empirical")
MEASURES = ROWS + ("common",)
PICKS = tuple((score, form) for score in SCORES for form in FORMS)
QUANTILES = (4, 16, 64, 256)
SIMPLE = tuple(
    [rule + "_" + k for k in PLAIN for rule in ("answer", "phrase")] + ["peak_first", "peak_field"]
)


def label(rule, score, form):
    return f"{rule}_{score}_{form}"


FORECASTS = tuple(label("plan", *pair) for pair in PICKS)
DIRECT = tuple(label("common", *pair) for pair in PICKS) + SIMPLE
EXPAND = tuple(label(k, *pair) for pair in PICKS for k in MEASURES)
RATES = ("initial",) + tuple(f"read{p}" for p in PREFIXES)
DIAGNOSTICS = ("blind", "hidden", "grid16", "grid4") + tuple("quantile" + str(p) for p in QUANTILES)
TRIALS = EXPAND + SIMPLE + RATES
FINAL = TRIALS + DIAGNOSTICS


def plain(view, n):
    row = np.arange(len(view["left"]))
    results = {}
    for score in PLAIN:
        j = np.zeros(len(row), dtype="i4") if score == "first" else view[score].argmax(1)
        p = view["extent"][row, j, 0]
        results["answer_" + score] = center(view["anchor"][row, j], n)
        results["phrase_" + score] = center((p[:, 0] + p[:, 1] - 1) * 0.5, n)
    results["peak_first"] = center(view["peak"][:, 0], n)
    results["peak_field"] = center(view["peak"][row, view["local_field"].argmax(1)], n)
    check(tuple(results) == SIMPLE)
    return results


def tabulate(view, score, form):
    check(score in SCORES and form in FORMS)
    power = 0.65 if form == "wide" else 1.5 if form == "sharp" else 1.0
    z = np.asarray(view[score], dtype="d")
    return choice(z, power, min(z.shape[1], 8))


def atoms(view, t, form, selected, prob, n, profile=None):
    """Integer utility of possible complete phrases for a single question."""
    if form == "point":
        a = view["edges"][t, selected]
        v = prob
    elif form == "empirical":
        check(profile is not None)
        base = np.floor(view["anchor"][t, selected]).astype("i4")
        a, v = profile.emit(base, prob, n)
    else:
        check(form in FORMS[:4])
        a = view["extent"][t, selected].reshape(-1, 2)
        p = view["mass"][t, selected]
        if form == "tight":
            p = p**1.5
            p = p / p.sum(1, keepdims=True)
        v = (p * prob[:, None]).reshape(-1)
    w = fixed(v)
    keep = w > 0
    check(w.sum() <= QUANTUM + len(w))
    return np.ascontiguousarray(a[keep], "i4"), w[keep]


def forecasts(view, n, score, form, profile=None):
    choice, prob = tabulate(view, score, form)
    for t, (j, p) in enumerate(zip(choice, prob, strict=True)):
        yield atoms(view, t, form, j, p, n, profile)


def family(terms, n):
    p = solve(*terms, n)
    focus, weight, _ = common(*terms, n)
    starts = np.vstack((p.start, focus))
    gain = np.vstack((p.gain, weight))
    check(weight.sum() <= p.total()[0])
    check(np.array_equal(values(*terms, starts), gain))
    return starts, gain


@dataclass(frozen=True)
class BookViews:
    methods: tuple[str, ...]
    starts: np.ndarray
    gain: np.ndarray

    def audit(self, n, active):
        items = TRIALS if active is None else FINAL
        check(items == self.methods and len(items) == len(set(items)))
        check(
            self.starts.shape == self.gain.shape
            and self.starts.ndim == 3
            and self.starts.shape[1:] == (len(items), len(WIDTHS))
        )
        check(
            self.starts.dtype.kind in "iu" and self.gain.dtype.kind in "iu" and len(self.starts) > 0
        )
        check((self.gain >= -1).all() and (self.gain <= QUANTUM + 5000).all())
        absent = np.array([k in SIMPLE for k in items])
        check(
            np.array_equal(self.gain < 0, np.broadcast_to(absent[None, :, None], self.gain.shape))
        )
        must = np.array([not k.startswith("independent_") for k in items])
        mask = nested(self.starts, n)
        check(mask[:, must].all())
        for s, f in PICKS:
            scores = self.gain[:, [items.index(label(k, s, f)) for k in MEASURES]].sum(-1)
            check((scores[:, 1] >= scores[:, 0]).all() and (scores[:, 0:1] >= scores[:, 2:]).all())
        if active is not None:
            check(active in FORECASTS)
            a, b, c = (self.gain[:, items.index(k)].sum(-1) for k in ("grid16", "grid4", active))
            check(((a <= b) & (b <= c)).all())
        return self


def encode(bank, n, profiles, active=None):
    view = restrict(bank, "all")
    emp = profiles["all"]
    lengths = bank["left"].shape[0]
    starts = {}
    gain = {}

    def push(k, x, y):
        check(k not in starts)
        starts[k] = x
        gain[k] = y

    for s, f in PICKS:
        pairs = forecasts(view, n, s, f, emp[0])
        x, g = zip(*(family(terms, n) for terms in pairs), strict=True)
        for k, pos, delta in zip(MEASURES, np.stack(x, axis=1), np.stack(g, axis=1), strict=True):
            push(label(k, s, f), pos, delta)
    for k, item in plain(view, n).items():
        push(k, item, np.full_like(item, -1))

    def extra(k, v, s="blend", f="clause", h=1, calibration=0, mode="all"):
        p = profiles[mode][calibration]
        runs = [solve(*t, n, step=h) for t in forecasts(v, n, s, f, p)]
        push(k, np.stack([r.start[0] for r in runs]), np.stack([r.gain[0] for r in runs]))

    extra("initial", restrict(bank, "initial"), mode="initial")
    for p in PREFIXES:
        extra(f"read{p}", restrict(bank, "read", p))
    if active is not None:
        s, f = PICKS[FORECASTS.index(active)]
        extra("blind", restrict(bank, "blind"), s, f)
        extra("hidden", restrict(bank, "hidden"), s, f, mode="initial")
        for h in (16, 4):
            extra(f"grid{h}", view, s, f, h=h)
        for p in QUANTILES:
            extra(f"quantile{p}", view, f="empirical", calibration=p)
    check(len(bank["left"]) == lengths and bank["left"].shape[1] == CANDIDATES)
    matrix = np.stack(list(starts.values()), axis=1).astype("i4")
    weights = np.stack(list(gain.values()), axis=1).astype("i8")
    return BookViews(tuple(starts), matrix, weights).audit(n, active)
