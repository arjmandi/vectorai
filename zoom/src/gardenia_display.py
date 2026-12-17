"""A common nested display and the same earlier full-resolution prior for all forecasts."""

from dataclasses import dataclass

import numpy as np

from .azalea_display import SOLVERS, STOP, atoms, decode
from .azalea_path import couple, grid
from .azalea_scope import contains, spread
from .bind import earned
from .gardenia_model import ESTIMATES as HEADS
from .gardenia_model import MODES
from .gardenia_signed import Signed
from .guten import WIDTHS, check
from .guten_windows import QUANTUM

KINDS = tuple(f"{k}_{n}" for k in MODES for n in HEADS) + ("raw_logit",)
BLENDS = ("coarse", "blend", "detail")
ESTIMATES = tuple(k + "_" + b for k in KINDS for b in BLENDS)
MENUS = tuple(k + "__" + rule for k in ESTIMATES for rule in SOLVERS)
PREVIOUS = "joint_exact_100_50"


def policy_names(chosen=None):
    if chosen is None:
        return MENUS
    check(
        chosen in MENUS
        and chosen.startswith(("full_flow_", "full_joint_"))
        and chosen.endswith("__coupled")
    )
    return MENUS + ("sentences", "unprotected")


@dataclass(frozen=True)
class Detail:
    spans: np.ndarray
    prior: np.ndarray
    index: np.ndarray
    coarse: np.ndarray
    extra: np.ndarray

    @classmethod
    def make(cls, pairs, limits, original, old):
        check((old >= 0).all() and len(old) == len(original))
        address = limits[pairs]
        ix = {tuple(x): j for j, x in enumerate(pairs.tolist())}
        left = limits.searchsorted(original[:, 0], "right") - 1
        right = limits.searchsorted(original[:, 1], "left")
        idx = np.array(
            [ix.get(key, len(pairs)) for key in zip(left.tolist(), right.tolist(), strict=True)],
            "i",
        )
        group = np.bincount(idx, weights=old, minlength=len(pairs) + 1)
        bottom = group + 0.001
        extent = np.vstack([address, original])
        return cls(extent, old, idx, 0.001 / bottom[:-1], old / bottom[idx])

    def allocate(self, w, mode):
        check(mode in BLENDS and len(w) == len(self.coarse))
        if mode == "coarse":
            return self.spans[: len(w)], w
        if mode == "blend":
            return self.spans, np.r_[0.5 * w, 0.5 * self.prior]
        coarse = 0.75 * w * self.coarse
        extra = 0.75 * np.r_[w, 0.0][self.index] * self.extra
        check(abs(coarse.sum() + extra.sum() - 0.75 * w.sum()) < 1.0e-9)
        return self.spans, np.r_[coarse, 0.25 * self.prior + extra]


def legal(g, raw, mass, scope):
    a, b = raw.T
    check((a >= 0).all() and (a < b).all() and (b <= len(g.cue)).all())
    if scope == "guard":
        a, b = g.left[a], g.right[b]
    elif scope == "sentences":
        a, b = g.bounds[g.sentence[a]], g.bounds[g.sentence[b - 1] + 1]
    else:
        check(scope == "unprotected")
    ids = (b - a <= WIDTHS[-1]) & (mass != 0)
    if not ids.any():
        return np.empty((0, 2), "i8"), np.empty(0, "i8")
    a, b = a[ids], b[ids]
    order = np.lexsort((b, a))
    spans = np.column_stack([a[order], b[order]])
    at = np.r_[0, 1 + np.flatnonzero((spans[:-1] != spans[1:]).any(1))]
    total = np.add.reduceat(mass[ids][order], at)
    keep = total != 0
    return spans[at][keep], total[keep]


def expose(g, raw, w, scope, limit=STOP):
    check(np.isfinite(w).all() and np.abs(w).sum() * QUANTUM < 2**52)
    mass = np.rint(w * QUANTUM).astype("i8")
    h, z = legal(g, raw, mass, scope)
    solver = Signed.make(h, z) if (z < 0).any() else grid(len(g.cue), h, z)
    plan = couple(solver, limit=limit)
    offers = {}
    for k in SOLVERS:
        choice = plan.choices[k]
        path = [spread(solver.decode(mask)) for mask in choice.mask]
        for j, runs in enumerate(path):
            check(sum(b - a for a, b in runs) <= WIDTHS[j])
            check(k == "independent" or not j or contains(runs, path[j - 1]))
            if scope != "unprotected":
                check(all(g.close(a, b, scope == "sentences") == (a, b) for a, b in runs))
            check(earned(runs, raw, mass) == choice.gain[j])
        offers[k] = (path, choice.gain)
    free = plan.choices["independent"].value
    greedy = max(plan.choices[k].value for k in ("middle", "forward", "backward"))
    cert = (
        len(h),
        len(solver.cells),
        plan.expanded,
        plan.calls,
        plan.states,
        free,
        greedy,
        plan.lower,
        plan.upper,
    )
    return offers, cert


def construct(d, i):
    sl = slice(*d["ptr"][i : i + 2])
    f = {f"{k}_{name}": d[k][sl, j] for k in MODES for j, name in enumerate(HEADS)}
    f["raw_logit"] = d["raw"][sl]
    check(tuple(f) == KINDS)
    return f


def build(guard, d, old, chosen=None):
    names = policy_names(chosen)
    requests = []
    coords = []
    gain = []
    sizes = []
    work = []
    pairs = [(k, "guard") for k in ESTIMATES]
    if chosen:
        pairs.extend((chosen.split("__")[0], kind) for kind in ("sentences", "unprotected"))
    for i in range(30):
        sl = slice(*d["ptr"][i : i + 2])
        location, mass = atoms(old, i, PREVIOUS)
        prior = Detail.make(d["pairs"][sl], d["limits"], location, mass / QUANTUM)
        fields = construct(d, i)
        table = {}
        for name, scope in pairs:
            k, b = name.rsplit("_", 1)
            raw, w = prior.allocate(fields[k], b)
            choices, cert = expose(guard, raw, w, scope)
            work.append(cert)
            if scope == "guard":
                for tag, (views, scores) in choices.items():
                    table[name + "__" + tag] = views, scores
            else:
                table[scope] = choices["coupled"]
        check(tuple(table) == names)
        for k in names:
            views, score = table[k]
            gain.append(score)
            requests.extend(views)
            for view in views:
                coords.extend(view)
                sizes.append(len(view))
    ans = dict(
        names=np.asarray(names),
        pieces=np.asarray(sizes, "i2").reshape(30, len(names), 3),
        coords=np.asarray(coords, "i").reshape(-1, 2),
        gain=np.asarray(gain, "i8").reshape(30, len(names), 3),
        proof=np.asarray(work, "i8").reshape(30, len(pairs), -1),
    )
    seen = [v for *_, views in decode(ans, names) for v in views]
    check(seen == requests)
    return ans
