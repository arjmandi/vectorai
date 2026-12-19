"""Collapse unvisited positions into boundary observations on the original passage path."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE
from .maple_data import Memory
from .native import extension
from .poplar import layout
from .rowan import check

HOME = CACHE / "linden"
RULES = ("flux", "average", "nearest", "self")
MODES = RULES + ("none",)
CHANNELS = 160
NARROW = 96
SCALES = (0.125, 0.1875, 0.25, 0.375, 0.5)
RATE = 0.25
SEED = 912241


def literal(z, idx, mode):
    """Solve the grounded principal minor, independently, in double precision."""
    n, d = z.shape
    x = np.asarray(idx)
    held = np.flatnonzero(x >= 0)
    active = x[held]
    check(active.size > 0 and (np.diff(active) > 0).all() and active[-1] < n)
    gone = np.setdiff1d(np.arange(n), active)
    out = np.zeros((len(x), 3 * d + 2))
    out[held, :d] = z[active]
    if not len(gone) or mode == "self":
        return out
    if mode == "flux":
        delta = np.diff(np.eye(n), axis=0)
        lap = delta.T @ delta
        # Each column gives the absorbed mass of a separate unit charge.
        weight = -lap[np.ix_(active, gone)] @ np.linalg.solve(
            lap[np.ix_(gone, gone)], np.eye(len(gone))
        )
        check(np.max(np.abs(weight.sum(0) - 1)) < 1e-10)
    else:
        weight = np.zeros((len(active), len(gone)))
        for j, t in enumerate(gone):
            if mode == "nearest":
                weight[np.argmin(abs(active - t)), j] = 1
            else:
                check(mode == "average")
                k = active.searchsorted(t)
                which = [i for i in [k - 1, k] if 0 <= i < len(active)]
                weight[which, j] = 1 / len(which)
    for h, valid in enumerate((gone[None, :] < active[:, None], gone[None, :] > active[:, None])):
        q = weight * valid
        total = q.sum(1)
        out[held, 3 * d + h] = total
        out[held, (1 + h) * d : (2 + h) * d] = (q @ z[gone]) / np.where(total > 1e-14, total, 1)[
            :, None
        ]
    return out


def recipients(pack, path):
    def indices(loc, valid):
        raw = loc - pack.begin[:, None]
        return np.where(valid & (raw >= 0) & (raw < pack.length[:, None]), raw, -1).astype("i")

    a = indices(path.early, path.first)
    b = indices(path.late, path.final)
    check(np.array_equal((a >= 0).sum(1), path.first.sum(1) - pack.begin - 1))
    check(np.array_equal((b >= 0).sum(1), path.keep.sum(1)))
    check(np.array_equal(np.take_along_axis(a, path.gather, axis=1), b))
    return a, b


@dataclass
class Store:
    code: np.ndarray
    ptr: np.ndarray

    @classmethod
    def load(cls, source):
        memory = Memory.load(source)
        return cls(np.ascontiguousarray(memory.doc, dtype="f"), memory.dp.astype("i"))

    def messages(self, addr, pack, path, mode, verify=False):
        if mode == "none":
            return ()
        check(mode in RULES and self.code.shape == (self.ptr[-1], CHANNELS))
        starts = self.ptr[addr]
        check(np.all(pack.length <= self.ptr[addr + 1] - starts))
        out = []
        for idx in recipients(pack, path):
            x = extension("linden").messages(self.code, starts, pack.length, idx, RULES.index(mode))
            check(x.shape == (*idx.shape, 3 * CHANNELS + 2))
            if verify:
                check(np.all(np.isfinite(x)) and (x[idx < 0] == 0).all())
                for j in range(len(idx)):
                    z = self.code[starts[j] : starts[j] + pack.length[j]]
                    alt = literal(z, idx[j], mode)
                    check(np.allclose(x[j], alt, rtol=1e-5, atol=2e-5))
            out.append(x)
        return tuple(out)


def prepare(book, cache, ix, mode, rate, method="heat", verify=False):
    data = book.data
    pack = data.batch(ix)
    path = layout(pack, book.inputs(ix, pack), method, rate)
    msg = cache.messages(data.addr[ix], pack, path, mode, verify)
    return pack, path, msg


def checkpoint(mode):
    check(mode in MODES)
    return HOME / (mode + ".safetensors")
