"""Frozen choices for list extraction. Every predicted interval has a physical witness."""

from dataclasses import dataclass

import numpy as np

from .caraway_scope import Scope
from .chervil import original_spans
from .ginkgo import price
from .guten import check
from .lupine_answer import COLUMNS, MISSING, decode
from .mulberry import Page
from .oregano import ARMS, K
from .oregano_field import Law

RULES = ("mode", "count", "classifier", "single", "posterior", "rank", "independent", "pool")
TAGS = tuple(k + "_" + t for k in ARMS for t in RULES)
INDEX = TAGS.index("structured_mode")
DIRECT = TAGS.index("direct_mode")


@dataclass(frozen=True)
class Decision:
    crop: int
    unit: tuple
    normalized: float
    raw: float


def pool(law, d, active):
    """Sum over every containing witness, keeping the first copy of tied proposals."""
    i, j = np.nonzero(np.isfinite(d.best[:, 1:]))
    check(len(i) > 0 and active > 0)
    # Index the same physical word in the other crops. Missing means zero support.
    pos, inv = np.unique(law.position, return_inverse=True)
    loc = np.full((len(law.bias), len(pos)), -1, "i")
    crops = np.repeat(np.arange(len(law.bias)), np.diff(law.ptr))
    loc[crops, inv] = np.arange(len(inv))
    source = d.path[i, j]
    lookup = loc[:, inv[source]]
    keep = np.arange(K)[None, :] <= j[:, None]
    left, right = lookup[..., 0], lookup[..., 1]
    fits = np.all((lookup >= 0) | ~keep[None, :, :, None], axis=(2, 3))
    v = (
        law.scores[left[:, :, 0], 0]
        + law.scores[right[:, np.arange(len(j)), j], 1]
        + law.bias[:, j + 1]
    )
    internal = law.scores[left[:, :, 1:], 2] + law.scores[right[:, :, :-1], 3]
    v += (internal * keep[:, 1:]).sum(2)
    check(fits[i, np.arange(len(i))].all())
    check(np.allclose(v[i, np.arange(len(i))], d.best[i, j + 1], atol=1e-10, rtol=0.0))
    check((v[fits] - np.broadcast_to(d.logz[:, None], v.shape)[fits] < 1e-10).all())
    prob = np.where(fits, np.exp(v - d.logz[:, None]), 0.0).sum(0) / active
    r = int(prob.argmax())
    raw = np.exp(v[fits[:, r], r]).sum() / active
    unit, _, _ = law.score(i[r], source[r, : j[r] + 1])
    return Decision(int(i[r]), unit, float(np.log(prob[r])), float(np.log(raw)))


def decide(law, d, active):
    allowed = np.isfinite(d.best[:, 1:])
    if not allowed.any():
        return [Decision(-1, (), MISSING, MISSING)] * len(RULES)
    count, empty = law.constant()
    actual = d.best[:, 1:]
    relative = actual - d.logz[:, None]
    solo = actual[:, 0] - np.logaddexp(actual[:, 0], 0.0)
    ranked = actual - np.log(np.arange(1, len(actual) + 1))[:, None]
    change = 0.5 * law.bias[:, 1:] + 0.125 * d.separate[:, 1:]
    choices = []
    for rule, x in zip(
        RULES[:-1],
        (
            actual,
            d.prob[:, 1:],
            law.bias[:, 1:] - count[:, None],
            actual[:, :1],
            relative,
            ranked,
            empty[:, None] + change,
        ),
        strict=True,
    ):
        available = allowed[:, : x.shape[1]]
        flat = np.where(available, x, -np.inf)
        if not available.any():
            choices.append(Decision(-1, (), MISSING, MISSING))
            continue
        i, j = map(int, np.unravel_index(flat.argmax(), flat.shape))
        k = j + 1
        path = d.independent if rule == "independent" else d.path
        unit, w, t = law.score(i, path[i, j, :k])
        if rule == "independent":
            check(abs(t - d.separate[i, k]) < 1e-10)
            v = change[i, j]
            h = empty[i] + v
        else:
            check(abs(w - actual[i, j]) < 1e-10)
            v = w
            h = relative[i, j]
            if rule == "single":
                h = solo[i]
            elif rule == "rank":
                v = ranked[i, j]
                h = v - d.logz[i]
        check(np.isfinite(h + v) and h <= 1e-10)
        choices.append(Decision(i, unit, float(h), float(v)))
    choices.append(pool(law, d, active))
    return choices


def predict(records):
    page = Page.from_reader(records[0])
    guard = Scope.make(records[0].bits, "wide")
    choices = []
    err = 0.0
    for p in records:
        law = Law.from_reader(page, p)
        d = law.solve()
        err = max(err, law.check(d))
        choices.extend(decide(law, d, len(page.windows)))
    word = np.full((len(TAGS), K, 2), -1, "i")
    source = np.full_like(word, -1)
    sizes = np.zeros(len(TAGS), "i1")
    costs = np.full(len(TAGS), -1, "i")
    scores = np.full((len(TAGS), len(COLUMNS)), MISSING, "d")
    witnesses = np.full(len(TAGS), -1, "i1")
    for j, w in enumerate(choices):
        if not w.unit:
            check(w.crop == -1)
            continue
        unit = w.unit
        k = len(unit)
        a, b = records[j // len(RULES)].info["data"][w.crop, :2]
        check(page.witness(unit, 30) and a <= unit[0][0] and unit[-1][1] <= b)
        original = original_spans(page.ids, unit)
        check(np.array_equal(page.ids.searchsorted(np.asarray(original)), unit))
        word[j, :k] = unit
        source[j, :k] = original
        scores[j] = w.normalized, w.raw
        witnesses[j] = w.crop
        costs[j] = price(unit, guard)
        sizes[j] = k
    decode(page.ids, word, source, sizes)
    return dict(
        word=word, source=source, sizes=sizes, costs=costs, scores=scores, witnesses=witnesses
    ), err
