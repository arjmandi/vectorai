"""Quote and charge document candidates, retaining original positional coordinates."""

from dataclasses import dataclass
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from .maple import forecast
from .pine import visible
from .pine_reader import infer
from .rowan import check
from .yew import FEE, METHODS, convert, planning


@dataclass
class Offers:
    ptr: np.ndarray
    pred: np.ndarray

    @classmethod
    def make(cls, work, model):
        ptr = np.r_[0, np.cumsum(work.d)]
        values = np.full((ptr[-1], 5), np.nan, dtype="f")
        for ix in work.chunks(64):
            args = work.arrays(ix)
            y = forecast(model, args)
            i, j = np.nonzero(args[-1])
            values[ptr[ix[i]] + j] = y[i, j]
        check(
            np.isfinite(values).all()
            and (values >= 0).all()
            and np.max(np.abs(np.add.reduceat(values, ptr[:-1], axis=0) - 1)) < 0.0002
        )
        return cls(ptr, values)

    def inputs(self, ix, pack):
        v = visible(pack.length)
        pos = self.ptr[ix, None] + np.where(v, np.arange(v.shape[1]), 0)
        check(np.array_equal(np.diff(self.ptr)[ix], pack.length))
        return self.pred[pos] * v[:, :, None]


@dataclass
class Paid:
    guess: np.ndarray
    charged: np.ndarray
    raw: np.ndarray
    active: np.ndarray
    endpoints: np.ndarray | None
    elapsed: float
    planning: float
    decoding: float

    def audit(self, work, m, f):
        work.audit(self.charged, m, f)
        check(self.raw.shape == (len(work.q), 7) and np.array_equal(work.full(), self.raw[:, 6]))
        early = np.unpackbits(self.active[:, 0], axis=1, bitorder="little")
        late = np.unpackbits(self.active[:, 1], axis=1, bitorder="little")
        check(
            (early >= late).all()
            and np.all(early.sum(1) == self.charged[:, 0] - work.q - 3)
            and np.all(late.sum(1) == self.charged[:, 1] - work.q - 3)
            and not early[np.arange(early.shape[1]) >= work.d[:, None]].any()
        )
        a, b = self.guess[:, 1:3].astype(int).T
        ids = np.arange(len(work.q))
        check(late[ids, a].all() and late[ids, b - 1].all())
        if self.endpoints is not None:
            v = self.endpoints
            check(
                v.shape == (len(ids), 385, 2)
                and np.isfinite(v).all()
                and not v[:, 1:][late == 0].any()
            )
            check(
                np.array_equal(v[:, 0].sum(1), self.guess[:, 4])
                and np.array_equal(v[ids, a + 1, 0] + v[ids, b, 1], self.guess[:, 3])
            )

    def points(self):
        check(self.endpoints is not None)
        late = np.unpackbits(self.active[:, 1], axis=1, bitorder="little")
        mask = np.column_stack((np.ones(len(late), bool), late > 0))
        return self.endpoints[mask]


def evaluate(work, nets, offers, offsets, text, method, rate, archive=False):
    """The selector sees only the estimated position distributions of the current pair."""
    check((method, rate) in METHODS and (rate == 1 or offers is not None))
    n = len(work.q)
    net = nets[int(method != "original")]
    output = np.empty((n, 6), "f")
    units = np.zeros((n, len(FEE)), int)
    active = np.zeros((n, 2, 48), np.uint8)
    endpoints = np.zeros((n, 385, 2), "f") if archive else None
    started = clock()
    plan = decode = 0.0
    pending = None

    def receive(ix, pack, layout, result):
        y = layout.scatter(np.asarray(result))
        output[ix] = pack.choose(y, layout.keep, work.rank[ix])
        if endpoints is not None:
            endpoints[ix, 0] = y[:, 0]
            i, j = np.nonzero(layout.keep)
            endpoints[ix[i], j - pack.begin[i] + 1] = y[i, j]

    for ix in work.chunks():
        t = clock()
        pack = work.packet(ix)
        x = None if rate == 1 else offers.inputs(ix, pack)
        layout, bill = planning(pack, x, method, rate)
        units[ix] = bill
        available = np.arange(pack.length.max())[None, :]
        pos = pack.begin[:, None] + np.minimum(available, pack.length[:, None] - 1)
        for k, stage in enumerate((layout.early, layout.late)):
            # Discard special rows and pad to a declared maximum of 384 positions.
            mask = np.zeros_like(pack.ids, bool)
            i, j = np.nonzero(stage)
            mask[i, stage[i, j]] = True
            y = np.take_along_axis(mask, pos, axis=1) & (available < pack.length[:, None])
            compressed = np.packbits(y, axis=1, bitorder="little")
            active[ix, k, : compressed.shape[1]] = compressed
        plan += clock() - t
        result = infer(net, *map(mx.array, layout.inputs()))
        mx.async_eval(result)
        if pending is not None:
            t = clock()
            receive(*pending)
            decode += clock() - t
        pending = ix, pack, layout, result
    t = clock()
    receive(*pending)
    raw = convert(work, output, offsets, text)
    end = clock()
    decode += end - t
    return Paid(output, units, raw, active, endpoints, end - started, plan, decode)
