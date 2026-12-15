"""Independent, fixed and random segment credit on the same small static table."""

from itertools import product

import numpy as np

from .coincidence import columns
from .coincident_reader import BAND, CONTEXT, Panel
from .library_search import order, standard
from .native import extension

SUITES = {
    "short": ("gloss", 256),
    "warm": ("combined", 256),
    "wide": ("combined", 1024),
    "plus": ("together", 1024),
}
ROLES = ("global", "words", "peaks", "fixed", "apart", "joint", "random")
CONFIGS = tuple(f"{k}_{j}" for k, j in product(SUITES, ROLES))
CONTROL = ROLES[:4]
LENGTHS = np.array([1.0, 2.0, 4.0])
RATES = 1 / LENGTHS


def parts(key):
    k, m = key.split("_")
    if k not in SUITES or m not in ROLES:
        raise ValueError("Check architecture")
    return k, m


def local(method):
    if method not in ROLES:
        raise ValueError("Unknown observation")
    return method not in ("global", "words")


def boundary(method):
    return method in ("fixed", "apart", "joint"), {"apart": 3, "joint": 5, "random": 5}.get(
        method, 0
    )


def selected(method):
    fixed, w = boundary(method)
    y = list(range(31 if fixed else 7))
    if w:
        for i in range(31, 49, 6):
            y.extend(range(i, i + (3 if w == 3 else 6)))
    return np.array(y, "i")


def bank(v):
    return extension("clue_peaks").Bank(v.ptr, v.x)


class Question:
    def __init__(self, x, wide):
        self.x = x
        self.wide = wide
        self.extra = {}

    def panel(self, group, width=512, word=True):
        x = self.x
        family, d = SUITES[group]
        if not 1 <= width <= 512:
            raise ValueError("Check depth")
        if d not in self.extra:
            y = x.dot(x.q["table" + str(d)], self.wide[d])
            self.extra[d] = (y, standard(y))
        focus = x.base
        raw = list(x.raw.values())
        norm = list(x.norm.values())
        add = [("gloss", 1.5)]
        if family in BAND:
            add.extend(((0, 1.0), (1, 1.0)))
        if family in CONTEXT:
            add.append(("raw", 3.5))
        add.append(("bekko", 1.5))
        for key, factor in add:
            a, b = self.extra[d] if key == "bekko" else x.channel(key)
            raw.append(a)
            norm.append(b)
            focus = focus + factor * b
        ids = order(focus, width).astype("i")
        raw.append(focus)
        norm.append(standard(focus))
        obs = x.b.build(ids, x.b.book.words, x.query, raw, norm, [], x.b.decay)
        extra = x.words(ids, "pairs") if word else None
        return Panel(ids, obs, extra)


def features(panel, method, peak=None):
    if method == "global":
        return panel.x
    if panel.extra is None:
        raise ValueError("Missing position probes")
    v = [panel.x, panel.extra[columns("pairs")]]
    if local(method):
        v.append(peak[selected(method)])
    return np.vstack(v)


def signal(book, query, ids, method="joint", rates=RATES):
    if not local(method):
        return None
    return book.panel(query, ids, rates, *boundary(method))


def predict(panel, method, tree, peak, offset):
    v = features(panel, method, peak)
    return Panel(panel.ids, v, None).choices("direct", tree, offset)


def reference(values, rates=RATES):
    """Enumerate all binary boundaries, counting fully tied maxima once."""
    x = np.maximum(np.asarray(values, "d"), 0)
    if x.ndim != 2 or x.shape[1] != 3 or not 1 <= len(x) <= 13:
        raise ValueError("Tiny reference only")
    n = len(x)

    def score(i, j):
        a, b, c = x[i:j].max(0)
        direct = np.minimum(x[i:j, 1], x[i:j, 2]).max()
        return np.array([a, b, c, min(b, c), direct, min(b, c) - direct])

    whole = score(0, n)
    out = [n, *whole[:5], abs(int(x[:, 1].argmax()) - int(x[:, 2].argmax())) / max(n - 1, 1)]
    for w in (1, 2, 4, 8):
        out.extend(np.mean([score(i, min(n, i + w)) for i in range(0, n, w)], 0))
    p = -np.expm1(-np.asarray(rates))
    total = np.zeros((3, 6))
    count = np.zeros(3)
    for gates in product((False, True), repeat=n - 1):
        ids = [0] + [i + 1 for i, t in enumerate(gates) if t] + [n]
        q = np.prod(np.where(np.array(gates, dtype=bool)[None], p[:, None], 1 - p[:, None]), 1)
        vals = np.sum([score(i, j) for i, j in zip(ids, ids[1:], strict=False)], 0)
        total += q[:, None] * vals
        count += q * (len(ids) - 1)
    return np.r_[out, (total / count[:, None]).ravel()]
