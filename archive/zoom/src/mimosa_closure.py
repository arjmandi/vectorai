"""Integrate before truncation, compress coordinates exactly and place protected views."""

from dataclasses import dataclass

import numpy as np

from .azalea_display import SOLVERS, STOP, closed
from .azalea_path import couple
from .azalea_scope import contains, spread
from .bind import earned
from .bind_cap import Layout
from .guten import WIDTHS, check
from .guten_windows import fixed
from .mimosa import KEEP
from .mimosa_features import WIDTH
from .mimosa_forecast import TOP
from .mimosa_spans import MODES, addresses
from .native import extension

QUANTUM = 1 << 40
SCOPES = ("sentences", "guard")
RESOLUTION = ("all", "first16", "first1024")
CAPS = (0, 1024)
NAMES = tuple(f"{k}_{j}" for k in SCOPES for j in RESOLUTION)


@dataclass
class Active:
    """Minimal interface needed by the integer capacity solver. No price ranking."""

    cells: np.ndarray
    length: np.ndarray
    edges: np.ndarray
    mass: np.ndarray

    @classmethod
    def from_spans(cls, spans, cost):
        s = np.asarray(spans)
        w = np.asarray(cost)
        check(s.ndim == 2 and s.shape[1] == 2 and w.shape == (len(s),))
        check(s.dtype.kind in "iu" and (s >= 0).all() and (s[:, 0] < s[:, 1]).all())
        check(w.dtype.kind in "iu" and (w >= 0).all() and w.sum() < (1 << 59))
        ok = w > 0
        coord, e = np.unique(s[ok].ravel(), return_inverse=True)
        a, b = e.reshape(-1, 2).T
        opened = np.bincount(a, minlength=len(coord)) - np.bincount(b, minlength=len(coord))
        present = opened.cumsum()[:-1] > 0
        cells = np.column_stack([coord[:-1], coord[1:]])[present].astype("i8")
        index = np.r_[0, present.cumsum()]
        length = (cells[:, 1] - cells[:, 0]).astype("i8")
        edges = np.column_stack([index[a], index[b]])
        check(
            np.array_equal(
                length.cumsum()[index[b] - 1] - np.r_[0, length.cumsum()][index[a]],
                s[ok, 1] - s[ok, 0],
            )
        )
        return cls(cells, length, edges, w[ok].astype("i8"))

    def decode(self, mask):
        return spread(self.cells[mask].tolist())

    def solve(self, budgets, **kwargs):
        return Layout.solve(self, budgets, **kwargs)


def geometry(y, guard):
    pos = (np.arange(y.ptr[-1]) + np.repeat(y.anchor - y.ptr[:-1], np.diff(y.ptr))).astype("i")
    check(pos.min() >= 0 and pos.max() < len(guard.cue))
    h = guard.sentence[pos]
    low = addresses(np.vstack([guard.bounds[h], guard.left[pos]]))
    high = addresses(np.vstack([guard.bounds[h + 1], guard.right[pos + 1]]))
    check((low <= pos).all() and (high > pos).all())
    return low, high


def integrate(y, logits, option, edges, i, logz, limit=CAPS[1]):
    k = i * KEEP
    l0, l1 = y.ptr[k], y.ptr[k + KEEP]
    x, b, d = logits
    low, high = edges
    return extension("mimosa_closure").integrate(
        x[l0:l1],
        y.ptr[k : k + KEEP + 1] - l0,
        b[k : k + KEEP],
        d,
        low[:, l0:l1],
        high[:, l0:l1],
        MODES.index(option.formula),
        float(logz),
        limit,
    )


def absolute(y, top):
    r = top[top[:, 0] >= 0]
    j = r[:, 0].astype(int)
    delta = y.anchor[j] - y.ptr[j]
    return r[:, 1:3].astype(int) + delta[:, None], r[:, 4]


def menu(y, guard, top, whole, empty):
    raw, p = absolute(y, top)
    for scope, (entries, n, legal, large) in zip(SCOPES, whole, strict=True):
        check(abs(legal + large + empty - 1) < 2e-8)
        check(len(entries) == (n if scope == "sentences" else min(n, CAPS[1])))
        s = entries[:, :2].astype("i8")
        m = entries[:, 2]
        check(np.all(s[:, 1] - s[:, 0] <= WIDTH) and m.sum() <= legal + 2e-8)
        check((s[:, 0] >= 0).all() and (s[:, 1] <= len(guard.cue)).all())
        check(scope != "sentences" or abs(m.sum() - legal) < 2e-8)
        yield scope, "all", s, m, n, legal, large
        for t in (16, TOP[-1]):
            u, v = closed(guard, raw[:t], p[:t], scope)
            check(v.sum() <= legal + 2e-8)
            yield scope, "first" + str(t), u, v, n, legal, large


def place(guard, scope, spans, mass, limit=STOP):
    weights = fixed(mass, QUANTUM)
    change = float(np.abs(weights / QUANTUM - mass).sum())
    check(change <= len(mass) / (2 * QUANTUM) + 1e-14)
    grid = Active.from_spans(spans, weights)
    result = couple(grid, limit=limit)
    offers = {}
    cache = {}
    for solver in SOLVERS:
        choice = result.choices[solver]
        path = []
        for j, mask in enumerate(choice.mask):
            key = mask.tobytes()
            if key not in cache:
                runs = grid.decode(mask)
                check(all(guard.close(a, b, scope == "sentences") == (a, b) for a, b in runs))
                cache[key] = runs, sum(b - a for a, b in runs), earned(runs, spans, weights)
            runs, words, credit = cache[key]
            check(words <= WIDTHS[j] and credit == choice.gain[j])
            check(solver == "independent" or not path or contains(runs, path[-1]))
            path.append(runs)
        offers[solver] = tuple(path)
    cert = dict(
        gains=np.stack([result.choices[k].gain for k in SOLVERS]),
        groups=len(spans),
        retained=float(mass.sum()),
        rounding=change,
        nonzero=int((weights > 0).sum()),
        cells=len(grid.length),
        expansions=result.expanded,
        calls=result.calls,
        states=result.states,
        independent=result.choices["independent"].value,
        greedy=max(result.choices[k].value for k in ("middle", "forward", "backward")),
        achieved=result.lower,
        upper=result.upper,
        unresolved=int(result.upper != result.lower),
    )
    return offers, cert
