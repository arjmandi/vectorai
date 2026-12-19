"""Small shared feature network and exact book-minibatch interval training."""

import numpy as np

from .guten import check
from .mimosa import HOME, KEEP
from .mimosa_features import prior
from .mimosa_spans import MODES, independent, joint
from .mimosa_teach import PARTS

HEADS = (*MODES, "independent")
HIDDEN = 32
SEED = 342961
EPOCHS = (3, 7, 12)
BASE, BASIS = (x.astype("f") for x in prior())
FEATURES = (113, 31)
L2 = 0.01
CAP = 5.0


def file(kind, mode, epoch):
    check(kind in PARTS and mode in HEADS and epoch in EPOCHS)
    return HOME / f"{kind}-{mode}-{epoch}.npz"


def coordinate_file(kind):
    check(kind in PARTS)
    return HOME / f"{kind}-scale.npz"


def initialize(inputs=FEATURES):
    rng = np.random.default_rng(SEED)
    d, p = inputs
    return dict(
        hidden=(rng.standard_normal((d, HIDDEN)) / np.sqrt(d)).astype("f"),
        center=np.zeros(HIDDEN, "f"),
        project=(rng.standard_normal((HIDDEN, 4)) / (4 * np.sqrt(HIDDEN))).astype("f"),
        skip=np.zeros((d, 4), "f"),
        passage=np.zeros(p, "f"),
        intercept=np.zeros(1, "f"),
        length=np.zeros(BASIS.shape[1], "f"),
    )


def forward(record, weights):
    x, z = record.x, record.z
    h = np.tanh(x @ weights["hidden"] + weights["center"])
    response = h @ weights["project"] + x @ weights["skip"]
    order = np.arange(len(z)) % KEEP
    belief = (-10.5 - 1.5 * np.log1p(order)).astype(x.dtype)
    passage = belief + z @ weights["passage"] + weights["intercept"]
    length = BASE + BASIS @ weights["length"]
    return response, passage, length, h


def backward(record, weights, h, dx, db, dl):
    x, z = record.x, record.z
    n = len(z) // KEEP
    y, b, l0 = ((r / n).astype(x.dtype) for r in (dx, db, dl))
    a = (y @ weights["project"].T) * (1 - h**2)
    return dict(
        hidden=x.T @ a,
        center=a.sum(0),
        project=h.T @ y,
        skip=x.T @ y,
        passage=z.T @ b,
        intercept=b.sum(keepdims=True),
        length=BASIS.T @ l0,
    )


def step(record, weights, mode, truth):
    x, b, length, h = forward(record, weights)
    if mode == "independent":
        loss, dx, db = independent(x, record.ptr, b, KEEP, truth)
        dl = np.zeros_like(length)
    else:
        summary, _, _, dx, db, dl = joint(x, record.ptr, b, length, KEEP, mode, truth)
        loss = summary[:, 3]
    grad = backward(record, weights, h, dx, db, dl)
    return float(loss.mean()), grad


def score(record, weights, mode, adjusted=True, limit=0, truth=None):
    """The unadjusted independent control uses the raw endpoint product."""
    x, b, length, _ = forward(record, weights)
    if mode == "independent":
        check(not weights["length"].any())
        mode = "endpoints"
        length = BASE if adjusted else np.zeros_like(BASE)
    else:
        check(adjusted)
    return joint(x, record.ptr, b, length, KEEP, mode, marks=truth, limit=limit)[:3]


class AdamW:
    def __init__(self, weights):
        self.w = weights
        self.m = {k: np.zeros_like(v) for k, v in weights.items()}
        self.v = {k: np.zeros_like(v) for k, v in weights.items()}
        self.t = 0

    def update(self, gradients, lr):
        self.t += 1
        check(self.w.keys() == gradients.keys())
        norm = np.sqrt(sum(np.square(g, dtype=float).sum() for g in gradients.values()))
        check(np.isfinite(norm))
        factor = CAP / max(norm, CAP)
        for k, value in self.w.items():
            g = gradients[k] * float(factor)
            check(g.shape == value.shape)
            self.m[k] *= 0.9
            self.m[k] += 0.1 * g
            self.v[k] *= 0.999
            self.v[k] += 0.001 * g**2
            velocity = self.m[k] / (1 - 0.9**self.t)
            power = self.v[k] / (1 - 0.999**self.t)
            value *= 1 - lr * L2
            value -= lr * velocity / (np.sqrt(power) + 1e-8)
        return float(norm)


def fit(records, truths, mode, epochs=EPOCHS[-1]):
    check(len(records) == len(truths) > 0 and mode in HEADS)
    rng = np.random.default_rng(SEED)
    state = AdamW(initialize((records[0].x.shape[1], records[0].z.shape[1])))
    sizes = {len(a.z) // KEEP for a in records}
    check(len(sizes) == 1)
    for epoch in range(1, epochs + 1):
        losses, norms = [], []
        lr = 0.006 if epoch <= 8 else 0.002
        for i in rng.permutation(len(records)):
            loss, g = step(records[i], state.w, mode, truths[i])
            check(np.isfinite(loss) and loss >= -1e-9)
            norms.append(state.update(g, lr))
            losses.append(loss)
        info = dict(
            epoch=epoch,
            saved=int(epoch in EPOCHS),
            steps=state.t,
            questions=len(records) * next(iter(sizes)),
            loss=float(np.mean(losses)),
            clipped=sum(v > CAP for v in norms),
            maximum=max(norms),
            rate=lr,
        )
        yield info, {k: v.copy() for k, v in state.w.items()}
