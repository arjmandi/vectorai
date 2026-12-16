"""Explicit AdamW, global clipping, deterministic per-microbatch dropout and loss scaling."""

import math
from dataclasses import dataclass

import mlx.core as mx

from .tally_model import SEED, Shape, arrays, objective

SHAPE = Shape()
RATE = 2e-5
GAIN = 5.0
EPOCHS = 4
ROWS = 16
LIMIT = 1536
SCALE = 64.0


def rate(step, total):
    if not 1 <= step <= total:
        raise ValueError("Check training step")
    warm = math.ceil(0.08 * total)
    return RATE * (step / warm if step <= warm else (total + 1 - step) / (total + 1 - warm))


@mx.compile
def adam(value, g, first, second, scaling, lr, decay, mfix, vfix):
    g = g * scaling
    u = 0.9 * first + 0.1 * g
    v = 0.999 * second + 0.001 * g * g
    direction = (u * mfix) / (mx.sqrt(v * vfix) + 1e-8)
    return value - lr * (direction + decay * value), u, v


@dataclass
class State:
    w: dict
    first: dict
    second: dict
    step: int = 0
    scale: float = SCALE

    @classmethod
    def initial(cls, w):
        def zeros():
            return {k: mx.zeros_like(v) for k, v in w.items()}

        return cls(w, zeros(), zeros())

    def update(self, grad, norm, total):
        if not (math.isfinite(norm) and norm >= 0 and self.scale > 0):
            raise ArithmeticError("Invalid norm or scale")
        if grad.keys() != self.w.keys():
            raise ValueError("Incomplete gradients")
        step = self.step + 1
        lr = rate(step, total)
        adj = mx.array(1 / (self.scale * max(1.0, norm)))
        mfix = mx.array(1 / (1 - 0.9**step))
        vfix = mx.array(1 / (1 - 0.999**step))
        rates = [mx.array(lr * t) for t in (1.0, GAIN)]
        penalties = [mx.array(v) for v in (0.0, 0.01)]
        for k, t in self.w.items():
            faster = k.startswith(("endpoint.", "count."))
            a, b, c = adam(
                t,
                grad[k],
                self.first[k],
                self.second[k],
                adj,
                rates[faster],
                penalties[t.ndim > 1],
                mfix,
                vfix,
            )
            self.w[k], self.first[k], self.second[k] = a, b, c
        self.step = step
        mx.eval(self.w, self.first, self.second)

    def gradient(self, frozen, batches, shape=SHAPE, dtype=mx.float16):
        n = sum(len(b.counts) for b in batches)
        if not n or len(batches) > ROWS:
            raise ValueError("Empty or oversized group")
        factor = self.scale / n
        fn = mx.value_and_grad(objective)
        agg = None
        loss = 0.0
        terms = 0.0
        for i, b in enumerate(batches):
            key = mx.random.key(SEED + ROWS * (1 + self.step) + i)
            (v, h), g = fn(self.w, frozen, arrays(b), key, factor, shape=shape, dtype=dtype)
            agg = g if agg is None else {k: y + agg[k] for k, y in g.items()}
            loss = loss + v
            terms = terms + h
            del g
            mx.eval(agg, loss, terms)
        gradnorm = mx.sqrt(mx.sum(mx.stack([mx.sum(x * x) for x in agg.values()])))
        norm = float(gradnorm) / self.scale
        return float(loss) / self.scale, terms / n, norm, agg

    def train(self, frozen, batches, total, shape=SHAPE, dtype=mx.float16):
        attempts = 0
        while True:
            attempts += 1
            value, metrics, norm, grad = self.gradient(frozen, batches, shape, dtype)
            if math.isfinite(norm) and math.isfinite(value):
                break
            if self.scale <= 1:
                raise FloatingPointError("Non-finite training step")
            del grad
            self.scale *= 0.5
        self.update(grad, norm, total)
        return value, metrics, norm, attempts
