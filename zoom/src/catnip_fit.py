"""Exact expected exposure across all maximal paths. No test inputs accepted."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize

from .catnip import KINDS, PENALTIES, TARGETS, Flow, catalog, incidence, loss, masks
from .catnip_features import DIMS, checksum, supervised
from .guten import check

SCHEDULE = tuple(product(KINDS, TARGETS, PENALTIES))


def key(k, t, penalty):
    check((k, t, penalty) in SCHEDULE)
    return f"{k}_{t}_{round(1e4 * penalty)}"


def initial():
    q = np.zeros(DIMS)
    q[3] = 3.0
    return q


@dataclass
class Panel:
    data: np.ndarray
    field: Flow
    signature: str

    @classmethod
    def load(cls, store, z, raw):
        edge, members, target, y = supervised(store, raw)
        check(len(y) == len(z) and members.shape == (1458, 4))
        ptr = [0]
        all_paths = []
        cells = []
        for i in range(len(store.pages)):
            loc = store.location(i)
            lengths = tuple(len(a) for a in store.pages[i].units)
            cat, _ = catalog(lengths)
            all_paths.append(cat)
            cells.append(masks(cat, edge[loc], len(lengths)))
            ptr.append(ptr[-1] + len(cat))
        check(ptr[-1] == 744102 and np.diff(ptr).max() == 15148)
        data = np.empty((ptr[-1], DIMS))
        for i, coords in enumerate(all_paths):
            x = z[store.location(i)]
            spans = incidence(coords, len(x)).sum(1)
            data[ptr[i] : ptr[i + 1]] = spans @ x
        flow = Flow(np.array(ptr), np.vstack(cells), members, target).prepare()
        tag = checksum(flow.ptr, flow.seen, flow.members, flow.target, data)
        return cls(data, flow, tag)

    def verify(self, kind, goal, ridge):
        beta = initial()
        v, d = loss(beta, self.data, self.field, kind, goal, ridge)
        direction = np.linspace(-0.75, 0.75, len(beta))
        a, _ = loss(beta + 1e-5 * direction, self.data, self.field, kind, goal, ridge)
        b, _ = loss(beta - 1e-5 * direction, self.data, self.field, kind, goal, ridge)
        delta = abs(d @ direction - (a - b) / 2e-5)
        check(delta < 1e-8)
        return float(delta), v

    def fit(self, kind, goal, ridge):
        tag = key(kind, goal, ridge)
        err, initial_value = self.verify(kind, goal, ridge)
        res = minimize(
            loss,
            initial(),
            args=(self.data, self.field, kind, goal, ridge),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=320, gtol=2e-7, ftol=1e-13, maxcor=16, maxls=40),
        )
        error = np.max(np.abs(res.jac))
        val, grad = loss(res.x, self.data, self.field, kind, goal, ridge)
        check(val == res.fun and np.array_equal(res.jac, grad))
        check(res.success and error < 3e-6 and np.isfinite(res.x).all() and val <= initial_value)
        return dict(
            tag=tag,
            kind=kind,
            goal=goal,
            penalty=ridge,
            groups=len(self.field.members),
            inputs=len(self.field.ptr) - 1,
            paths=len(self.data),
            largest=int(np.diff(self.field.ptr).max()),
            initial=float(initial_value),
            loss=float(val),
            reward=float(ridge * (res.x @ res.x) / 2 - val),
            grad=float(error),
            direction=err,
            iterations=res.nit,
            evaluations=res.nfev,
            panel=self.signature,
            beta=checksum(res.x),
        ), res.x
