"""Differentiable forward field with separate outside and continuation factors."""

import mlx.core as mx

from .almond_fit import PARAMETERS, WIDTH
from .almond_net import Trainer as Base
from .almond_net import assign
from .almond_net import initial as original
from .guten import check
from .oregano import ARMS, CAP, SIZE, K

N_PARAMETERS = PARAMETERS + (SIZE - 2) * (384 + 1)


def shift(x, offset):
    n = x.shape[-1]
    if offset >= n:
        return mx.zeros_like(x)
    return mx.concatenate([mx.zeros_like(x[..., :offset]), x[..., :-offset]], axis=-1)


def rolling(x):
    # Positive dyadic sums. 30 = 16 + 8 + 4 + 2. Avoid subtraction of almost equal prefixes.
    check(CAP == 30)
    a = x + shift(x, 1)
    b = a + shift(a, 2)
    c = b + shift(b, 4)
    d = c + shift(c, 8)
    return d + shift(c, 16) + shift(b, 24) + shift(a, 28)


def log_scores(z):
    diff = z[..., :4] - z[:, :, :1, :4]
    outer = mx.clip(diff[..., :2], -12.0, 4.0)
    inner = mx.clip(diff[..., 2:] / 2.0, -6.0, 2.0)
    count = mx.clip(z[:, :, 0, 4:] - z[:, :, 0, 4:5], -5.0, 5.0)
    return mx.concatenate([outer, inner], axis=-1), count


def partition(d, mask):
    s, e = mask[..., 0], mask[..., 1]
    v = mx.exp(d)
    first = mx.where(s, v[..., 0], 0.0)
    last = mx.where(e, v[..., 1], 0.0)
    later = mx.where(s, v[..., 2], 0.0)
    earlier = mx.where(e, v[..., 3], 0.0)
    pending = rolling(first)
    parts = [mx.ones_like(first[..., 0])]
    for k in range(K):
        parts.append(mx.sum(pending * last, axis=-1))
        if k < K - 1:
            h = shift(mx.cumsum(pending * earlier, axis=-1), 1)
            pending = rolling(h * later)
    return mx.stack(parts, axis=-1)


def penalties(z, mask, target, num):
    d, b = log_scores(z)
    legal = mx.concatenate([mask, mask], axis=-1)
    log_norm = mx.log1p(mx.sum(mx.where(legal, mx.exp(d), 0.0), axis=2))
    hits = mx.sum(mx.where(target, d, 0.0), axis=2)
    role = mx.mean(
        log_norm - hits / mx.maximum(1.0, mx.sum(target, axis=2).astype(mx.float32)), axis=-1
    )
    rank = mx.take_along_axis(b, num[..., None], axis=-1)[..., 0]
    count = mx.logsumexp(b, axis=-1) - rank
    total = mx.sum(partition(d, mask) * mx.exp(b), axis=-1)
    complete = mx.log(total) - rank - mx.sum(hits, axis=-1)
    direct = 0.5 * (role + count)
    joint = 0.5 * direct + 0.25 * complete
    return mx.stack([direct, joint, complete, role, count], axis=0)


def weights(mask, count, reweight):
    active = mx.any(mask[..., 0], axis=2)
    w = (
        mx.where(active, mx.where(count > 1, 4.0, mx.where(count == 1, 1.0, 0.25)), 0.0)
        if reweight
        else active.astype(mx.float32)
    )
    return w / mx.maximum(0.25, mx.sum(w, axis=1, keepdims=True))


def losses(z, mask, target, num, reweight=True):
    return mx.sum(penalties(z, mask, target, num) * weights(mask, num, reweight)[None], axis=-1)


def objective(z, mask, target, num, mode):
    score = losses(z, mask, target, num)[ARMS.index(mode)]
    w = mx.where(mx.any(num > 1, axis=1), 3.0, 1.0)
    return mx.sum(score * w) / mx.sum(w)


def initial(dtype):
    net, state = original(dtype)
    for k in ("qa_outputs.weight", "qa_outputs.bias"):
        old = state[k]
        check(old.shape[0] == 2)
        state[k] = mx.concatenate(
            [old, old, mx.zeros((K + 1, *old.shape[1:]), dtype=old.dtype)], axis=0
        )
    check(sum(v.size for v in state.values()) == N_PARAMETERS)
    assign(net, state)
    mx.eval(net.w, state)
    return net, state


def predict(net, inputs):
    z = net.forward(*inputs).astype(mx.float32)
    return z.reshape(-1, WIDTH, z.shape[1], SIZE)


class Trainer(Base):
    def __init__(self, mode, n):
        import mlx.optimizers as optim

        check(mode in ARMS and n > 0)
        self.n = n
        self.net, self.state = initial(mx.float16)
        self.opt = optim.AdamW(learning_rate=1.5e-5, weight_decay=0.01, bias_correction=True)
        self.scale = 16.0

        def value(state, x, y):
            assign(self.net, state)
            return self.scale * objective(predict(self.net, x), *y, mode)

        self.grad = mx.value_and_grad(value)
