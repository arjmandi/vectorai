"""Matched acquisition and training inputs. Evaluation labels stay separate."""

from dataclasses import dataclass
from hashlib import sha256

import mlx.core as mx
import numpy as np

from .linden import SCALES, SEED, Store, prepare
from .linden_net import inputs
from .pine_data import Train, chunks, supervision
from .rowan import check
from .rowan_data import FIT


@dataclass
class Panel:
    data: Train
    store: Store
    key: str

    @classmethod
    def load(cls, part):
        check(part in (*FIT, "tune"))
        train = Train.load(part)
        store = Store.load(train.book.data)
        check(store.code.dtype == np.dtype("f") and np.isfinite(store.code).all())
        h = sha256(store.ptr.tobytes())
        h.update(memoryview(store.code))
        return cls(train, store, h.hexdigest())

    @property
    def lengths(self):
        return self.data.book.data.lengths

    def batch(self, mode, ix, r, verify=False):
        t = self.data
        pack, path, z = prepare(t.book, self.store, ix, mode, r, verify=verify)
        target = supervision(pack, path, t.logits, t.book.data.ptr, ix, t.gold)
        return inputs(pack, path, z), tuple(map(mx.array, target)), pack, path, z


def schedules(pool):
    rng = np.random.default_rng(SEED + 1)
    batches = []
    for _ in range(2):
        groups = [(key, ix) for key, t in pool.items() for ix in chunks(t.lengths, rng)]
        rng.shuffle(groups)
        rates = []
        while len(rates) < len(groups):
            rates.extend(rng.permutation(SCALES))
        batches.append([(*g, float(v)) for g, v in zip(groups, rates[: len(groups)], strict=True)])
    return batches


def tag(jobs):
    h = sha256()
    for k, ix, rate in jobs:
        h.update(k.encode())
        h.update(np.array([len(ix), int(rate * 16)], "i").tobytes())
        h.update(ix.astype("i").tobytes())
    return h.hexdigest()
