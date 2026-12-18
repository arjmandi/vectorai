"""Read the sealed forecasts, with private observations behind a per-request account."""

from dataclasses import dataclass

import numpy as np

from .cress_fit import score
from .cress_store import PAID, after, before, measures, open_book, table
from .guten import check
from .poppy_store import PER
from .velocity_store import check_seals


@dataclass(frozen=True)
class Request:
    edges: tuple
    index: np.ndarray
    groups: np.ndarray
    inputs: np.ndarray
    kernels: np.ndarray
    prior: np.ndarray

    @property
    def starts(self):
        a, b = self.edges[0].shape
        return np.array([0, a, a + b])

    def intervals(self):
        a, b = self.edges[0].shape
        return (slice(None, a), slice(a, a + b), slice(a + b, None))


@dataclass(frozen=True)
class Purchased:
    post: np.ndarray
    measurements: np.ndarray


class Account:
    def __init__(self, groups, post, measurements):
        self.__groups = groups
        self.__post = post
        self.__paid = measurements
        self.seen = np.zeros(int(groups.max()) + 1, bool)
        self.order = []
        self.outputs = 0

    def buy(self, i):
        check(isinstance(i, (int, np.integer)) and 0 <= i < len(self.seen) and not self.seen[i])
        self.seen[i] = True
        self.order.append(int(i))
        loc = self.__groups == i
        obs = self.__paid[loc]
        check(np.all(obs[:, 0] == obs[0, 0]) and obs[0, 0] > 0)
        self.outputs += int(obs[0, 0])
        return Purchased(self.__post[loc], obs)


@dataclass(frozen=True)
class Archive:
    groups: np.ndarray
    post: np.ndarray
    measurements: np.ndarray

    def account(self):
        return Account(self.groups, self.post, self.measurements)


def books(split):
    check_seals("CRESS-FITTED", "CRESS-FIT-CODE", "CRESS-FIT-PLAN")
    for j, ((r, src, paid), run) in enumerate(
        zip(measures(split), table(split + "_forecast"), strict=True)
    ):
        check(
            run["split"] == split
            and run["book"] == r["book"]
            and run["source"] == src["sha"]
            and run["reply"] == paid["sha"]
        )
        check(int(run["fold"]) == (j % 4 if split == "val" else -1))
        s = before(r, src)
        p = after(paid, s)
        z = open_book(run, "forecast")
        check(tuple(z["fields"]) == s.fields + tuple("paid." + k for k in PAID))
        v = score(np.stack([z["prior"], z["post"]], axis=1))
        check(v.shape == (len(p), 2, 2))
        records = []
        for i, (piece, links) in enumerate(zip(s.rows(), s.layout.links(), strict=True)):
            sl, cov, idx, ids, inputs = piece
            groups = idx.reshape(-1)
            req = Request(links, s.layout.index[i], groups, inputs, cov, v[sl, 0].copy())
            archive = Archive(groups, v[sl, 1].copy(), p[sl].copy())
            check(len(ids) == len(inputs) and len(req.prior) == len(groups))
            records.append((req, archive))
        check(len(records) == PER)
        yield r, run, records
