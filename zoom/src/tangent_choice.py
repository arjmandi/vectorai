"""Frozen families, matched ablations and independent selection for each head."""

from dataclasses import dataclass

import numpy as np

from .tangent import Memory, Regression, features

RIDGES = (1e-6, 1e-4, 1e-2, 1.0)
TANGENTS = (0.125, 0.5)
RULES = (
    "pc",
    "pc_fit",
    "am",
    "omp",
    "kvs",
    "am_rel",
    "omp_rel",
    "kvs_rel",
    "moment",
    "moment_exact",
    "synth",
    "learn",
    "direct",
    "field",
    "field_plain",
    "synth_field",
)


@dataclass(frozen=True)
class Fit:
    name: str
    group: str
    pool: str
    memory: Memory
    reg: float
    deriv: float
    exact: bool
    loss: float
    rmse: float
    zerror: float

    @property
    def key(self):
        return self.loss, self.name

    def row(self):
        return dict(
            name=self.name,
            group=self.group,
            pool=self.pool,
            penalty=self.reg,
            derivative=self.deriv,
            exact=int(self.exact),
            loss=self.loss,
            relative_y=self.rmse,
            rmse_z=self.zerror,
        )


def candidates(group, model, q, train, test, truth, mode, equality=None):
    """Reuse the validation probabilities for every refit on the same keys."""
    if mode not in ("standard", "relative", "keys", "simple", "learned"):
        raise ValueError("Check candidate mode")
    raw = model.cast()
    p, _, z, _ = features(test, raw)
    err_z = float(np.sqrt(np.mean((z - truth.z) ** 2)))
    norm = max(truth.energy, 1e-30)

    def score(mem, penalty=-1.0, deriv=0.0, exact=False):
        mem = mem.cast()
        name = (
            group
            if penalty < 0
            else f"{group}_r{penalty:g}_v{deriv:g}" + ("_exact" if exact else "")
        )
        y = p @ mem.v.astype(float)
        err_y = float(np.sum((y - truth.y) ** 2) / norm)
        loss = err_y + 0.05 * err_z**2
        if not np.isfinite(loss):
            raise ArithmeticError("Non-finite model")
        pool = "field" if deriv > 0 or exact else "direct"
        if mode == "learned":
            pool = "field" if penalty < 0 or deriv > 0 else "matched"
        return Fit(name, group, pool, mem, penalty, deriv, exact, loss, np.sqrt(err_y), err_z)

    out = [score(model)]
    if mode != "standard":
        fit = Regression(q, model, train)
        derivatives = (0.0,) if mode in ("relative", "simple") else (0.0, *TANGENTS)
        for t in derivatives:
            for penalty in RIDGES:
                out.append(score(fit.fit(penalty, t), penalty, t))
                if equality is not None:
                    out.append(score(fit.fit(penalty, t, equality), penalty, t, True))
    return out


def choose(all_rows):
    if len({r.name for r in all_rows}) != len(all_rows):
        raise ValueError("Candidate names must be distinct")

    def take(*groups, pool=None, raw=None, exact=None):
        rows = [
            r
            for r in all_rows
            if (not groups or r.group in groups)
            and (not pool or r.pool == pool)
            and (raw is None or raw == (r.reg < 0))
            and (exact is None or exact == r.exact)
        ]
        if not rows:
            raise ValueError(f"No readers for {groups}, {pool}, {raw}, {exact}")
        return min(rows, key=lambda r: r.key)

    result = {name: take(name) for name in ("am", "omp", "kvs", "am_rel", "omp_rel", "kvs_rel")}
    result["pc"] = take("pc", raw=True)
    result["pc_fit"] = take("pc", raw=False, pool="direct")
    result["moment"] = take("moment", pool="direct")
    result["moment_exact"] = take("moment", exact=True)
    result["synth"] = take("direct64", "direct256", pool="direct")
    result["learn"] = take("field64", "field256", pool="field")
    result["direct"] = take(pool="direct")
    result["field"] = take(pool="field")
    group = result["field"].group
    result["field_plain"] = take(
        group, pool="matched" if group.startswith("field") else "direct", raw=False
    )
    result["synth_field"] = take(result["synth"].group, pool="field")
    for a, b in (("field", "field_plain"), ("synth", "synth_field")):
        x, y = result[a].memory, result[b].memory
        if not np.array_equal(x.b, y.b) or not np.array_equal(x.k, y.k):
            raise ArithmeticError("A matched comparison changed the keys or their weights")
    return {name: result[name] for name in RULES}
