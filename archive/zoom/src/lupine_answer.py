"""Reference-free maximum supported answer, posterior mass and legal screen threshold."""

import numpy as np

from .caraway_scope import Scope
from .chervil import original_spans
from .data import RESULTS
from .ginkgo import price
from .guten import check
from .lupine_model import METHODS, WIDTH, Batch, restrictions
from .mulberry import SIZE
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

ARMS = ("fixed", *METHODS)
RULES = ("mode", "count")
TAGS = tuple(a + "_" + t for a in ARMS for t in RULES) + ("independent",)
COLUMNS = ("posterior", "raw")
PRIMARY = "revised_mode"
INDEX = TAGS.index(PRIMARY)
MISSING = -1e6


def models():
    check_seals("LUPINE-FIT-CODE", "LUPINE-FITTED", "LUPINE-MODEL", "LUPINE-ANSWER-PLAN")
    path = RESULTS / "lupine_weights.npz"
    check(table("lupine_inputs")[0]["sha"] == digest(path))
    with np.load(path) as f:
        y = dict(f)
    check(tuple(y) == METHODS)
    for k, beta in y.items():
        check(beta.shape == (WIDTH,) and np.all(abs(beta) <= restrictions(k) + 1e-12))
    return dict(fixed=np.zeros(WIDTH), **y)


def selected(dist, row, method):
    z = dist.best[row, 1:] if method == "mode" else dist.probabilities[row, 1:]
    return int(np.argmax(z)) + 1


def decode(ids, word, source, sizes):
    out = []
    for u, v, k in zip(word, source, sizes, strict=True):
        check(0 <= k <= SIZE and (u[k:] == -1).all() and (v[k:] == -1).all())
        unit = tuple((int(a), int(b)) for a, b in u[:k])
        key = tuple((int(a), int(b)) for a, b in v[:k])
        check(original_spans(ids, unit) == key)
        out.append((unit, key))
    return out


def predict(records, coefs):
    samples = [r[2] for r in records]
    batch = Batch.make(samples)
    n, m = len(records), len(TAGS)
    powers = {}
    high = 0.0
    for arm, beta in coefs.items():
        d = batch.predict(beta, single=arm == "single")
        high = max(high, batch.area.verify(d))
        powers[arm] = d
    prior = batch.predict(coefs["fixed"], single=True)
    high = max(high, batch.area.verify(prior))
    word = np.full((n, m, SIZE, 2), -1, "i")
    source = np.full_like(word, -1)
    sizes = np.zeros((n, m), "i1")
    costs = np.full((n, m), -1, "i")
    scores = np.full((n, m, 2), MISSING)
    for i, (p, page, s) in enumerate(records):
        guard = Scope.make(p.bits, "wide")
        lo = batch.area.ptr[i]
        solo = np.where(s.layout.mask, s.prior, -np.inf)
        endpoint = float(np.log1p(np.exp(solo).sum(0)).sum())
        prices = {}
        for j, tag in enumerate(TAGS):
            if tag == "independent":
                d, k, norm = prior, 1, endpoint
            else:
                arm, policy = tag.split("_")
                d = powers[arm]
                k = selected(d, i, policy)
                norm = d.logz[i]
            value = d.best[i, k]
            if not np.isfinite(value):
                check(not np.isfinite(d.best[i, 1:]).any())
                continue
            unit = d.choice(s.layout, lo, i, k)
            check(page.witness(unit, 30) and len(unit) == k)
            key = original_spans(page.ids, unit)
            check(np.array_equal(page.ids.searchsorted(np.asarray(key)), unit))
            if unit not in prices:
                prices[unit] = price(unit, guard)
            sizes[i, j] = k
            costs[i, j] = prices[unit]
            word[i, j, :k] = unit
            source[i, j, :k] = key
            scores[i, j] = [value - norm, value]
            check(value <= norm + 1e-10)
        decode(page.ids, word[i], source[i], sizes[i])
    return dict(word=word, source=source, sizes=sizes, costs=costs, scores=scores), high


def validate(data, n):
    check(tuple(data["tags"]) == TAGS and tuple(data["columns"]) == COLUMNS)
    check(data["word"].shape == data["source"].shape == (n, len(TAGS), SIZE, 2))
    t = data["sizes"]
    check(t.shape == (n, len(TAGS)) and data["scores"].shape == (*t.shape, 2))
    mask = t > 0
    check((t >= 0).all() and (t <= SIZE).all() and np.isfinite(data["scores"]).all())
    check((data["scores"][~mask] == MISSING).all() and (data["scores"][mask, 0] < 1e-8).all())
    check((data["costs"][~mask] == -1).all() and (data["costs"][mask] >= t[mask]).all())
    check((mask == mask[:, :1]).all() and (t[:, TAGS.index("single_mode")] <= 1).all())
    check(
        (
            data["word"][:, TAGS.index("single_mode")]
            == data["word"][:, TAGS.index("single_count")]
        ).all()
    )
    check((t[:, -1] <= 1).all() and (data["scores"][:, ::2, 0] <= 1e-8).all())
    return data
