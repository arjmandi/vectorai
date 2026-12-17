"""Replay a causal buyer. Keep the forecast and all paid outcomes strictly separate."""

from dataclasses import dataclass

import numpy as np

from .beacon import full_fees
from .beacon_field import POWERS, SIZE
from .pear import CONTROLS, Evidence, features
from .queue_budget import SEED, Delivery, Purchases, decide, exhaustive
from .rowan import check
from .trail import verify_trace
from .yew import HOME, METHODS
from .yew_record import reply


def estimate(state):
    """Compute every permitted layout before opening any response file."""
    w = state.work
    n = len(w.ask)
    m = len(METHODS)
    bits = np.zeros((m, n, 2, 48), dtype=np.uint8)
    y = Evidence(*(np.full((n, m), np.nan) for _ in range(5)))
    for ix in w.chunks():

        def observe(k, early, late, idx=ix):
            v = np.packbits(np.stack((early, late), axis=1), axis=2, bitorder="little")
            bits[k, idx, :, : v.shape[2]] = v

        forecast, _ = state.inputs(ix)
        x = features(forecast, w.q[ix], w.d[ix], observe)
        for k in vars(y):
            getattr(y, k)[ix] = getattr(x, k)
    return y.audit(), bits


@dataclass
class Store:
    raw: np.ndarray
    paid: np.ndarray

    @classmethod
    def load(cls, stage, state, pages, y, bits):
        raw = []
        costs = []
        w = state.work
        for k in range(len(METHODS)):
            p = reply(stage, k, state, pages)
            with np.load(HOME / stage / f"read{k}.npz") as f:
                check(np.array_equal(f["active"], bits[k]))
            check(np.max(np.abs(p.paid[:, 2] / (12 * w.full()) - y.work[:, k])) < 1e-12)
            raw.append(p.raw.reshape(*state.ids.shape, 7))
            costs.append(p.paid[:, 2:4].reshape(*state.ids.shape, 2))
        return cls(np.stack(raw), np.stack(costs))

    def buyer(self, layout):
        check(
            layout.shape == self.raw.shape[1:3]
            and layout.dtype.kind in "iu"
            and layout.min() >= 0
            and layout.max() < len(self.raw)
        )
        charges = np.zeros((len(layout), 2), np.int64)

        def fetch(i, j):
            k = layout[i, j]
            np.add.at(charges, i, self.paid[k, i, j])
            return self.raw[k, i, j]

        return Purchases(len(layout), fetch), charges

    def audit(self, layout, pay, charges):
        i, j = np.nonzero((pay.mask[:, None] & POWERS) > 0)
        k = layout[i, j]
        expected = np.zeros_like(charges)
        np.add.at(expected, i, self.paid[k, i, j])
        check(
            np.array_equal(expected, charges) and np.array_equal(pay.raw[i, j], self.raw[k, i, j])
        )
        return np.bincount(k, minlength=len(METHODS))


def audit(store, z, fields):
    store.audit(z.physical)
    verify_trace(store.trace, store.mask)
    a = z.choice.checked(fields)
    used = (store.mask[:, None] & POWERS) > 0
    check(np.array_equal((full_fees(fields) * used).sum(1), store.total))
    check(
        np.all((a.act.mask & store.mask) == a.act.mask)
        and np.all(SIZE[a.act.mask] <= SIZE[store.mask])
    )


def serve(method, store, fields, inputs):
    if method == "eight":
        a = exhaustive(fields["prior"], store)
        z = Delivery(a, a.act)
    else:
        z = decide(method if method in CONTROLS else "queue", store, *inputs, SEED)
    audit(store, z, fields)
    return z


def cached(service, ids, models):
    """Cache only a deterministic proposal purchased before the first joint read."""
    lookup = {}

    def quote(i, j, full):
        key = bool(full)
        if key not in lookup:
            packet, x, stat = service.read(
                models["exchange" if full else "equilibrium"],
                np.column_stack((i, ids[i, j])),
                64,
                full,
            )
            check(stat["pairs"] == len(i))
            lookup[key] = (i.copy(), j.copy(), packet, x)
        a, b, v, w = lookup[key]
        check(np.array_equal(a, i) and np.array_equal(b, j))
        return v.copy(), w.copy()

    return quote
