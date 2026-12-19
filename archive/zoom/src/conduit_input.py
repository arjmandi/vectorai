"""Only the observed location can be used to price an opening."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .conduit import DIM, ITEMS
from .dividend import One, valid

WIDTH = {"simple": 90, "span": 90 + DIM}


@dataclass(frozen=True)
class Quote:
    pointer: np.ndarray
    packet: np.ndarray
    extra: np.ndarray

    @classmethod
    def load(cls, archive, lengths, training=False):
        require(
            set(archive) == {"pointer", "packet", "extra"} and lengths.shape == (len(lengths), 8),
            "Wrong opening inputs",
        )
        self = cls(**archive)
        j = self.pointer
        n = len(lengths)
        r = 8 * n if training else n
        require(
            n > 0
            and j.shape == (r,)
            and j.dtype.kind in "iu"
            and np.all((0 <= j) & (j < 8))
            and (not training or np.array_equal(j, np.tile(np.arange(8), n))),
            "Opening address mismatch",
        )
        valid(self.packet, lengths.ravel() if training else lengths[np.arange(n), j])
        x = self.extra
        require(
            x.shape == (r, DIM) and x.dtype == np.float32 and np.isfinite(x).all(),
            "Corrupt uncertainty",
        )
        t = x.reshape(r, -1, len(ITEMS))
        p = t[:, :, [0, 2, 3, 4, 5, 6, 10, 11]]
        require(
            (t >= -1e-6).all()
            and (p <= 1 + 1e-6).all()
            and (t[:, :, 0] > 0).all()
            and (t[:, :, 2] + t[:, :, 3] <= 1.000001).all()
            and (t[:, 0, 0] >= t[:, 1, 0] - 1e-6).all()
            and (t[:, 0, 1] <= t[:, 1, 1] + 1e-6).all(),
            "Inconsistent mass, overlap or entropy",
        )
        return self

    def restrict(self, j):
        require(
            j.shape == (len(self.pointer) // 8,)
            and j.dtype.kind in "iu"
            and np.all((0 <= j) & (j < 8))
            and np.array_equal(self.pointer, np.tile(np.arange(8), len(j))),
            "Missing training addresses",
        )
        pos = np.arange(len(j)) * 8 + j
        return Quote(j, self.packet[pos], self.extra[pos])

    def observe(self, context, j, distribution):
        require(np.array_equal(j, self.pointer) and len(j) == len(context.bag), "Unpriced location")
        access = One(context.y["lengths"], lambda i, _: self.packet[i])
        i = np.arange(len(j))
        x = context.inputs(i, j, access(i, j))
        values = {"simple": x}
        if distribution:
            values["span"] = np.column_stack((x, self.extra))
        for name, a in values.items():
            require(
                a.dtype == np.float32 and a.shape == (len(i), WIDTH[name]) and np.isfinite(a).all(),
                "Changed inputs",
            )
        return access, values
