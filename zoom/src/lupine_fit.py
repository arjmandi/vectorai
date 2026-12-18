"""Complete-answer likelihood on fitting pages only."""

from dataclasses import dataclass

import numpy as np

from .caraway import TRAIN, path, read, records
from .caraway_features import pages
from .caraway_labels import Truth
from .chervil import original_spans
from .guten import check
from .lupine_inputs import samples
from .lupine_model import WIDTH, Batch, restrictions
from .mulberry import SIZE


def annotations():
    for r in records("source"):
        if r["split"] != TRAIN:
            continue
        gold = read(path(r["shard"], "gold"), r["gold"])
        for j, ((s, kind, _), g) in enumerate(zip(pages(r), gold, strict=True)):
            if kind == "fit":
                yield r["shard"], j, s["id"], Truth.make(s, g, kind)


def target(page, truth):
    check(len(truth.text) <= 1)
    if not truth.text:
        return ()
    key = truth.text[0]
    if not 1 <= len(key) <= SIZE:
        return ()
    u = tuple(map(tuple, page.ids.searchsorted(np.asarray(key))))
    if not page.witness(u, 30):
        return ()
    return u if original_spans(page.ids, u) == key else ()


def fitting():
    for (p, page, s), (key, j, ident, t) in zip(samples("fit"), annotations(), strict=True):
        check((p.shard, p.j, p.s["id"]) == (key, j, ident))
        yield page, s, s.layout.convert(target(page, t)), t


@dataclass
class Target:
    start: np.ndarray
    end: np.ndarray
    index: np.ndarray
    count: np.ndarray

    @classmethod
    def make(cls, ptr, units, single):
        check(len(ptr) == len(units) + 1)
        items = [u if not single or len(u) <= 1 else u[:0] for u in units]
        x = np.concatenate([a + u for a, u in zip(ptr[:-1], items, strict=True)])
        return cls(*x.T, np.arange(len(items)), np.asarray(list(map(len, items)), "i"))

    def observed(self, z, b):
        return z[self.start, 0].sum() + z[self.end, 1].sum() + b[self.index, self.count].sum()

    def difference(self, g, c):
        g[self.start, 0] -= 1
        g[self.end, 1] -= 1
        c[self.index, self.count] -= 1


@dataclass
class Problem:
    bank: list
    targets: list
    n: int

    @classmethod
    def make(cls, examples):
        bank, targets = [], []
        n = 0
        for items in examples:
            batch = Batch.make([t[0] for t in items])
            lists = [t[1] for t in items]
            bank.append(batch)
            targets.append(tuple(Target.make(batch.area.ptr, lists, k) for k in (False, True)))
            n += len(items)
        return cls(bank, targets, n)

    def loss(self, beta, mode):
        single = mode == "single"
        gradient = beta.copy()
        value = 0.5 * beta @ beta
        for batch, targets in zip(self.bank, self.targets, strict=True):
            z, b = batch.raw(beta)
            result = batch.area.solve(z, b, single=single)
            y = targets[int(single)]
            value += result.logz.sum() - y.observed(z, b)
            g = result.marginals
            c = result.probabilities
            y.difference(g, c)
            gradient += batch.backward(g, c)
        check(np.isfinite(value) and np.isfinite(gradient).all())
        return float(value), gradient

    def fit(self, mode, verbose):
        from scipy.optimize import minimize

        bounds = restrictions(mode)
        call = 0

        def f(beta):
            nonlocal call
            value, g = self.loss(beta, mode)
            call += 1
            if verbose and (call <= 2 or call % 10 == 0):
                print(
                    "likelihood",
                    mode,
                    call,
                    round(value / self.n, 8),
                    round(float(abs(g).max()), 5),
                    flush=True,
                )
            return value, g

        initial = np.zeros(WIDTH)
        result = minimize(
            f,
            initial,
            method="L-BFGS-B",
            jac=True,
            bounds=list(zip(-bounds, bounds, strict=True)),
            options={"maxiter": 100, "ftol": 1e-10, "gtol": 1e-5, "maxls": 45},
        )
        check(result.status in (0, 1))
        beta = result.x
        check((abs(beta) <= bounds + 1e-13).all())
        value, g = self.loss(beta, mode)
        check(abs(value - result.fun) < 1e-9 and np.max(np.abs(g - result.jac)) < 1e-8)
        raw = value - beta @ beta * 0.5
        norm = float(abs(beta - np.clip(beta - g, -bounds, bounds)).max())
        return beta, dict(
            model=mode,
            status=int(result.status),
            iterations=int(result.nit),
            calls=call,
            variables=int((bounds > 0).sum()),
            active=int(((bounds > 0) & (abs(beta) >= bounds - 1e-9)).sum()),
            n=self.n,
            objective=value,
            nll=float(raw / self.n),
            penalty=float(beta @ beta * 0.5),
            projected=norm,
        )
