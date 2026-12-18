"""Independent answer decisions from one request. Group ids never enter this module."""

from dataclasses import dataclass

import numpy as np

from .guten import check

SIZES = (0, 48, 112, 224)
FAMILIES = {"neutral": (0,), "orders": (0, 1, 2, 3), "assign": (0, 4, 5, 6), "all": tuple(range(7))}
SCALES = (("025", 0.25), ("05", 0.5), ("1", 1), ("2", 2), ("4", 4))
METHODS = ("bluebell", "daisy")


@dataclass(frozen=True)
class Observations:
    model: str
    lookup: np.ndarray
    words: np.ndarray
    values: np.ndarray
    internal: np.ndarray | None = None
    features: np.ndarray | None = None

    def verify(self):
        n = len(self.lookup)
        v = len(self.values)
        check(n > 0 and self.lookup.shape == self.words.shape == (n, 4))
        check(self.model in METHODS and self.lookup.dtype.kind in "iu")
        check(np.array_equal(np.unique(self.lookup), np.arange(v)))
        check(
            (self.words >= 0).all()
            and (self.words <= SIZES).all()
            and (np.diff(self.words, axis=1) >= 0).all()
        )
        # One physical item belongs to exactly one request. Within a request only
        # unchanged views share their observation. No answer can be reused across ids.
        check(np.array_equal(np.diff(self.lookup, axis=1) == 0, np.diff(self.words, axis=1) == 0))
        owners = np.full(v, -1, "i")
        owners[self.lookup] = np.arange(n)[:, None]
        check(np.all(owners[self.lookup] == np.arange(n)[:, None]))
        if self.model == "bluebell":
            check(self.values.shape == (v, 7, 3, 2))
            check(self.internal.shape == (v, 7, 8, 5, 3) and self.features.shape == (v, 7, 512))
            check(np.isfinite(self.internal).all() and np.isfinite(self.features).all())
            check(
                np.isfinite(self.values[:, :4]).all() and np.isfinite(self.values[:, 4:, :2]).all()
            )
            check(np.isnan(self.values[:, 4:, 2]).all())
        else:
            check(self.values.shape == (v, 36, 3) and np.isfinite(self.values).all())
            check(self.internal is None and self.features is None)
        return self


@dataclass(frozen=True)
class Policy:
    model: str
    name: str
    family: str
    signal: str
    kind: str
    paid: int
    prior: int = 0
    graph: int = 0
    setting: int = 0


def bundle(model, parts):
    check(model == "bluebell")
    parts = list(parts)
    base = np.cumsum([0] + [len(z["logp"]) for z in parts])[:-1]
    addr = np.vstack([z["lookup"] + offset for z, offset in zip(parts, base, strict=True)])

    def join(k):
        return np.concatenate([z[k] for z in parts])

    return Observations(
        model, addr, join("words"), join("logp"), join("internal"), join("features")
    ).verify()


def winner(score):
    check(score.shape[-1] == 3 and np.isfinite(score).all())
    return score.argmax(-1).astype("i1")


def assignment(x):
    """The likelihood for choosing i equals positive i plus the other two negatives."""
    check(x.shape[-2:] == (3, 2) and np.isfinite(x).all())
    identity = np.eye(3, dtype="i8")
    direct = np.where(identity == 1, x[..., None, :, 0], x[..., None, :, 1]).sum(-1)
    support = x[..., 0] - x[..., 1]
    check(np.allclose(direct - support, x[..., 1].sum(-1, keepdims=True), rtol=1e-12, atol=1e-12))
    return support


def raw_bluebell(data):
    for channel, t in enumerate(("full", "first")):
        x = data.values[..., channel].astype("d")
        ordinary = x[:, :4]

        def vote(indices, ordinary=ordinary):
            return np.eye(3)[winner(ordinary[:, indices])].sum(axis=1)

        def pair(tag, family, paid, score, t=t):
            return Policy(data.model, t + "_" + tag, family, t, "raw", paid), winner(score)[
                data.lookup
            ]

        for j in range(4):
            yield pair(
                "base" if j == 0 else f"order{j}",
                "neutral" if j == 0 else "orders",
                1,
                ordinary[:, j],
            )
        yield pair("rotations", "orders", 3, ordinary[:, 1:].mean(1))
        yield pair("mean", "orders", 4, ordinary.mean(1))
        yield pair("vote", "orders", 4, vote([0, 1, 2, 3]))
        support = assignment(x[:, 4:, :2])
        for token, multiplier in SCALES:
            value = ordinary[:, 0] + multiplier * support
            yield pair("flow" + token, "assign", 4, value)
        yield pair("support", "assign", 3, support)
        # Match the earlier forced binary reader. Its exact ties go to no.
        decision = np.asarray(ordinary[:, 0, 0] <= ordinary[:, 0, 1], "i1")[data.lookup]
        yield Policy(data.model, t + "_forced", "neutral", t, "raw", 1), decision


def raw_daisy(data):
    x = data.values.astype("d")

    def pair(name, z, prior=False, tag="final"):
        return Policy(data.model, name, "letter", tag, "raw", 1 + int(prior), int(prior)), winner(z)

    y = x[:, -1][data.lookup]
    base = y[:, :1]
    yield pair("letter", y)
    yield pair("subtract", y - base, True)
    for token, multiplier in SCALES:
        yield pair("flow" + token, y + multiplier * (y - base), True)
    for j in range(35):
        yield pair(f"depth_{j + 1}", x[:, j][data.lookup], tag="history")
    for j in (4, 8):
        yield pair(f"average_{j}", x[:, -j:].mean(1)[data.lookup], tag="history")


def raw(data):
    yield from (raw_bluebell if data.model == "bluebell" else raw_daisy)(data)
