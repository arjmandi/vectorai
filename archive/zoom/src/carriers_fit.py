"""Shape and compress a finite-strength address function without a query from its test book."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .bearings import weights
from .compass import BITS, Packet, Plan, Shared, average, lexical, unit
from .compass_fit import Ridge, Target, Weights, angular, full, moments, top8

TABLES = ("prior", "isolated", "carried", "mixed", "average", "missing")
PANELS = ("general", "book")


def dictionary(name, base, counts, sums, only, carried):
    if name not in TABLES or not all(a.shape == base.table.shape for a in (sums, only, carried)):
        raise ValueError("Check alternatives")
    if counts.shape != (len(base.table),) or counts.min() < 0:
        raise ValueError("Count table does not match vocabulary")
    if name == "prior":
        return base
    if name == "isolated":
        out = only
    elif name == "carried":
        out = unit(carried)
    elif name == "missing":
        out = base.table.copy()
        out[counts == 0] = unit(carried[counts == 0]) if np.any(counts == 0) else out[:0]
    else:
        total = sums + 8.0 * carried.astype(float)
        out = unit(total) if name == "mixed" else total / (counts[:, None] + 8.0)
    return Shared(out.astype("<f2"), base.query, base.dual)


@dataclass(frozen=True, order=True)
class Recipe:
    table: str
    mode: str
    panel: str
    fit: str
    bits: int

    @property
    def name(self):
        return f"{self.table}-{self.mode}-{self.panel}-{self.fit}-{self.bits:02d}"

    def eligible(self):
        if self.mode == "none":
            return ("vector",)
        if self.fit == "raw":
            return ("raw_" + self.mode,)
        if self.mode == "max":
            return ("maximum",)
        where = ["field"]
        if self.table == "prior":
            where.append("old_dict")
        where.append("common" if self.panel != "book" else "new")
        return tuple(where)


def menu():
    for panel, b in product(PANELS, BITS):
        for fit in ("low", "high"):
            yield Recipe("prior", "none", panel, fit, b)
    for name, mode in product(TABLES, ("tilt", "max")):
        yield Recipe(name, mode, "analytic", "raw", 16)
        for b in BITS:
            for fit in ("slope", "angular"):
                yield Recipe(name, mode, "analytic", fit, b)
            for panel, fit in product(PANELS, ("fitted", "flat", "weighted", "adjust")):
                yield Recipe(name, mode, panel, fit, b)


ALL = {item.name: item for item in menu()}


def choose(maps):
    if len(maps) != 2 or any(k.keys() != ALL.keys() for k in maps):
        raise ValueError("Need every score for both development books")
    best = {}
    for key, spec in ALL.items():
        score = sum(obj[key] for obj in maps) / len(maps)
        if not np.isfinite(score):
            raise ValueError("Missing validation metric")
        for family in spec.eligible():
            value = (-score, key)
            if family not in best or value < best[family]:
                best[family] = value
    selection = {tag: ALL[v[1]] for tag, v in best.items()}
    policy = selection["field"]
    selection["drop_dict"] = replace(policy, table="prior")
    if policy.panel in PANELS:
        selection["swap_panel"] = replace(policy, panel=PANELS[1 - PANELS.index(policy.panel)])
    for name in TABLES:
        for f in ("slope", "angular"):
            selection[f"{name}_{f}"] = Recipe(name, "tilt", "analytic", f, 8)
    return selection


def probe_set(base, values, ids, ptr, seed=41714):
    n = len(base)
    if n < 2 or n % 2 or len(ids) != len(values) or n // 2 > len(ids):
        raise ValueError("Mixed panel needs an even size with sufficient positions")
    w = weights(ids, ptr, ids)
    keep = np.random.default_rng(seed).choice(len(ids), n // 2, replace=False, p=w / w.sum())
    return unit(np.vstack((base, values[keep]))), keep


def scalar(y, forecast, focus=None, penalty=1e-5):
    """Minimize the mean weighted error plus a quadratic penalty around one."""
    if y.shape != forecast.shape or y.ndim != 2 or not y.size or penalty <= 0:
        raise ValueError("Check residual shape")
    num = np.einsum("ij,ij->j", y, forecast)
    den = np.einsum("ij,ij->j", forecast, forecast)
    if focus is not None:
        if focus.shape != (len(y), 8) or focus.min() < 0 or focus.max() >= y.shape[1]:
            raise ValueError("Wrong set of emphasized passages")
        rows = np.arange(len(y))[:, None]
        selected = forecast[rows, focus]
        np.add.at(num, focus, 31.0 * y[rows, focus] * selected)
        np.add.at(den, focus, 31.0 * selected**2)
    prior = len(y) * penalty
    return np.clip((num + prior) / (den + prior), 0.0, 2.0)


class Family:
    """One word-response geometry and one calibration set. Reuse moments between bit depths."""

    def __init__(self, q, y, d, m, forecast):
        self.y, self.forecast = y, forecast
        self.d, self.m = d, m
        if forecast is not None:
            self.dy = y - q @ d.center.T
            self.dl = forecast - q @ m.center.T
            self.flat = scalar(self.dy, self.dl)
            self.weighted = scalar(self.dy, self.dl, top8(y))
        self.analytic = y is None

    def solve(self, spec, dual, x, r):
        if spec.fit == "raw":
            n = len(self.d.center)
            return Weights(np.empty((n, 0)), np.zeros(n), np.ones(n))
        if not 0 < r <= dual.shape[1]:
            raise ValueError("No room for the requested correction")
        if spec.mode == "none":
            return Ridge(x, self.y, r, 0.001 if spec.fit == "low" else 0.05).direct()
        if spec.fit == "fitted":
            return Ridge(x, self.y, r, 0.001).corrections(self.forecast)[1]
        if spec.fit == "slope":
            lam = np.ones(len(self.d.center))
        elif spec.fit == "angular":
            lam = angular(self.d, self.m)
        elif spec.fit in ("flat", "weighted", "adjust"):
            lam = self.flat if spec.fit == "flat" else self.weighted
        else:
            raise ValueError("Unknown estimator")
        z = (self.d.center - lam[:, None] * self.m.center) @ dual[:, :r]
        if spec.fit != "adjust":
            return Weights(z, np.zeros(len(z)), lam)
        residual = self.dy - lam * self.dl
        update = Ridge(x, residual, r, 0.05).direct()
        return Weights(z + update.coef, update.bias, lam)


def lookup(u, table, ids, ptr, modes, block=24):
    """Build only those scores which the selected writers need."""
    code, inv = np.unique(ids, return_inverse=True)
    words = table[code].astype(float)
    out = {m: np.empty((len(u), len(ptr) - 1)) for m in modes}
    for start in range(0, len(u), block):
        sl = slice(start, start + block)
        for k, buf in out.items():
            buf[sl] = lexical(u[sl], words, inv, ptr, k)
    return out


class Writer:
    def __init__(self, base, values, ids, ptr, standard, dev=None, panels=PANELS):
        self.ids, self.ptr = ids, ptr
        self.dev = dev
        self.plans = {
            k: Plan.make(ids, ptr, len(base.table), base.digest(), base.width, k)
            for k in (False, True)
        }
        self.stats = moments(values, ptr)
        ordered, self.sample = probe_set(standard, values, ids, ptr)
        n = len(standard)
        self.positions = {
            "general": np.arange(n),
            "book": np.r_[0 : n // 2, n : n + n // 2],
        }
        if not set(panels).issubset(PANELS):
            raise ValueError("Wrong fitting directions")
        used = sorted(set(i for k in panels for i in self.positions[k]))
        self.select = {k: np.searchsorted(used, self.positions[k]) for k in panels}
        self.select["analytic"] = None
        self.u = ordered[np.asarray(used, dtype=int)]
        self.count = len(used)
        if dev is not None:
            self.u = np.vstack((self.u, unit(dev["v"])))
            self.w = weights(ids, ptr, dev["ids"])
            self.coords = self.pool(self.u) @ base.query
        self.y = full(values, ptr, self.u) if len(self.u) else None
        if dev is not None:
            self.check = Target(self.pool(self.y))

    def pool(self, values):
        return average(values[self.count :], self.dev["ptr"], self.w)

    def evaluate(self, blob, shared, binding, lex):
        p = Packet.read(blob, shared, binding)
        np.testing.assert_array_equal(p.idf(self.dev["ids"]), self.w)
        score = Weights(p.coef, p.bias, p.lam).score(self.coords, lex)
        result = self.check.compare(score).summary()
        del result["selection"]
        return dict(**result, utility=result["overlap"] - 0.25 * result["error"])

    def candidates(self, shared, specs):
        if len({s.table for s in specs}) != 1:
            raise ValueError("Supply the matching table")
        binding = shared.digest()
        lexical_modes = {s.mode for s in specs if s.mode != "none"}
        word = moments(self.ids, self.ptr, shared.table) if lexical_modes else None
        fit_modes = {s.mode for s in specs if s.mode != "none" and s.panel != "analytic"}
        if self.dev is not None:
            fit_modes.update(lexical_modes)
        pred = (
            lookup(self.u, shared.table, self.ids, self.ptr, sorted(fit_modes)) if fit_modes else {}
        )
        for mode, panel in product(("none", "tilt", "max"), ("analytic", *PANELS)):
            group = [s for s in specs if (s.mode, s.panel) == (mode, panel)]
            if not group:
                continue
            plan = replace(self.plans[mode != "none"], binding=binding)
            sl = self.select[panel]
            lex = self.pool(pred[mode]) if self.dev is not None and mode != "none" else None
            if sl is None:
                q = x = obs = forecast = None
            else:
                q, obs = self.u[sl], self.y[sl]
                x = q @ shared.query
                forecast = pred[mode][sl] if mode != "none" else None
            family = Family(q, obs, self.stats, word, forecast)
            for spec in sorted(group):
                r = plan.room(spec.bits)
                coeff = family.solve(spec, shared.dual, x, r)
                blob = coeff.write(plan, spec.mode, spec.bits)
                metrics = self.evaluate(blob, shared, binding, lex) if self.dev is not None else {}
                row = dict(
                    candidate=spec.name,
                    width=coeff.coef.shape[1],
                    bytes=len(blob),
                    avg_lambda=float(coeff.lam.mean()),
                    **metrics,
                )
                yield spec, row, blob
            del family, forecast, q, obs
