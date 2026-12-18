"""Same feature basis and prompt order for ordinary and grouped supervision."""

from dataclasses import dataclass

import numpy as np

from .clover import FAMILIES, Policy, winner
from .guten import check

BLUE = ("score", "local", "forward", "gate64", "gate128")
LETTER = ("final", "history", "change", "margin")
LAMBDA = (1, 10, 100)  # hundredths
TREES = (32, 96)


@dataclass(frozen=True)
class Design:
    model: str
    family: str
    signal: str
    prior: bool
    kind: str

    def policies(self):
        cost = len(FAMILIES[self.family]) if self.model == "bluebell" else 1
        pairs = (
            [(g, j) for g in (0, 4) for j in LAMBDA]
            if self.kind == "ridge"
            else [(0, j) for j in TREES]
        )
        for graph, n in pairs:
            name = f"{self.kind}_{self.family}_{self.signal}_{int(self.prior)}_{graph}_{n}"
            yield Policy(
                self.model,
                name,
                self.family,
                self.signal,
                self.kind,
                cost * (1 + int(self.prior)),
                int(self.prior),
                graph,
                n,
            )


def designs(model):
    check(model in ("bluebell", "daisy"))
    for family in FAMILIES if model == "bluebell" else ["letter"]:
        for signal in BLUE if model == "bluebell" else LETTER:
            for prior in (False, True):
                for kind in ("ridge", "boost"):
                    if kind == "boost" and signal == "gate128":
                        continue
                    yield Design(model, family, signal, prior, kind)
        if model == "bluebell" and family in ("neutral", "orders", "assign"):
            yield Design(model, family, "wide", False, "ridge")


def flat(x):
    return x.reshape(len(x), -1).astype("f", copy=False)


def summary(x):
    check(x.shape[-1] in (2, 3) and np.isfinite(x).all())
    j = x.argmax(-1)
    return np.column_stack(
        (flat(x), flat(x - x.mean(axis=-1, keepdims=True)), flat(np.eye(x.shape[-1], dtype="f")[j]))
    )


def probabilities(data, cols):
    pieces = []
    for j in cols:
        width = 2 if j >= 4 else 3
        pieces.append(summary(data.values[:, j, :width].transpose(0, 2, 1)))
    return np.column_stack(pieces)


def letter(data, signal):
    x = data.values.astype("f", copy=False)
    if signal == "final":
        return [summary(x[:, -1])]
    pieces = [summary(x)]
    if signal in ("change", "margin"):
        first = np.diff(x, axis=1)
        pieces.extend([flat(first), flat(np.diff(first, axis=1))])
    if signal == "margin":
        d = x - np.roll(x, 1, axis=-1)
        switch = np.diff(winner(x), axis=1) != 0
        pieces.extend([flat(np.diff(d, axis=1)), flat(switch)])
    return pieces


def small(data, d):
    cols = FAMILIES[d.family]
    pieces = [probabilities(data, cols)]
    if d.signal != "score":
        if d.kind == "ridge":
            if d.signal == "wide":
                pieces.append(flat(data.features[:, cols]))
            else:
                pieces.append(data.features[:, cols].mean(axis=1, dtype="f"))
        internal = np.take(data.internal, cols, axis=1)
        pieces.append(flat(internal[:, :, :, 2, :]))
        if d.signal in ("forward", "gate64", "gate128"):
            pieces.append(flat(internal[:, :, :, :2, :]))
        if d.signal in ("gate64", "gate128"):
            step = 3 if d.signal == "gate64" else 4
            pieces.append(flat(internal[:, :, :, step, :]))
    return pieces


def blocks(data, d, h=(0, 1, 2, 3)):
    check(d.model == data.model and len(h) > 0)
    tables = small(data, d) if d.model == "bluebell" else letter(data, d.signal)
    widths = data.words[:, h].reshape(-1, 1).astype("f")
    loc = data.lookup[:, h].ravel()
    yield widths
    blank = np.repeat(data.lookup[:, 0], len(h))
    for k, t in enumerate(tables):
        check(np.isfinite(t).all())
        yield t[loc]
        if d.prior and (k == 0 or d.model == "daisy"):
            yield t[blank]
            if d.model == "daisy" or d.kind == "boost":
                yield t[loc] - t[blank]
