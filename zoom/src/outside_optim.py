"""Same optimizer as the count reader. Matched minibatches for each comparison."""

import math

import mlx.core as mx
import numpy as np

from .outside_data import WIDTHS
from .outside_field import prepare
from .outside_model import SEED, SHAPE, objective
from .tally_optim import State

BATCH = 32
EPOCHS = 3


def schedule(frame, epoch, batch=BATCH):
    """Shuffle lengths in small pools. Every order is independent of learned scores."""
    if epoch not in range(1, EPOCHS + 1) or batch < 1:
        raise ValueError("Check epoch or batch")
    rng = np.random.default_rng(SEED + epoch)
    take = rng.permutation(len(frame.i))
    # Every pair can occur at every width. Mix new crops independently across passes.
    mode = rng.integers(len(WIDTHS), size=len(take))
    n, _, m = frame.dimensions(take, np.asarray(WIDTHS)[mode])
    length = n + m + 3
    block = batch * 32
    order = np.concatenate(
        [
            start + np.argsort(length[start : start + block], kind="stable")
            for start in range(0, len(take), block)
        ]
    )
    pieces = [order[start : start + batch] for start in range(0, len(take), batch)]
    return [(take[t], mode[t]) for t in (pieces[i] for i in rng.permutation(len(pieces)))]


def training(study, kind, take, mode, dtype=mx.float16):
    if study.targets is None:
        raise ValueError("Missing supervision")
    batch = study.pack(take, mode)
    frame = prepare(batch, study.bank, kind, dtype)
    targets = tuple(map(mx.array, study.targets.partition(take, batch)))
    return batch, frame, targets


class Trainer(State):
    def gradient(self, frozen, frame, targets, shape, dtype):
        n = len(frame[0])
        fn = mx.value_and_grad(objective)
        key = mx.random.key(SEED + self.step + 100)
        (v, terms), g = fn(
            self.w, frozen, frame, targets, key, self.scale / n, shape=shape, dtype=dtype
        )
        magnitude = mx.sqrt(mx.sum(mx.stack([mx.sum(x * x) for x in g.values()])))
        mx.eval(v, terms, g, magnitude)
        return float(v) / self.scale, terms, float(magnitude) / self.scale, g

    def advance(self, frozen, frame, targets, total, shape=SHAPE, dtype=mx.float16):
        attempts = 0
        while True:
            attempts += 1
            value, stats, scale, grad = self.gradient(frozen, frame, targets, shape, dtype)
            if math.isfinite(value) and math.isfinite(scale):
                break
            if self.scale <= 1:
                raise FloatingPointError("Non-finite training loss or gradient")
            self.scale /= 2
            del grad
        self.update(grad, scale, total)
        return value, np.asarray(stats), scale, attempts
