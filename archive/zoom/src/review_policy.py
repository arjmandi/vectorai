"""Offline training label choices. At deployment the first prediction needs no reply."""

import numpy as np

from .review_spend import DEPTH, order, prices
from .review_value import Regressor, observations

GOALS = ("annotation", "distribution", "blend")
MODELS = ("mean", "ridge", "tree")
NAMES = ("uncertain", *(f"{m}_{k}" for m in MODELS for k in GOALS))
AFFORD = (16, 8, 4, 2)


def weight(goal):
    return {"annotation": 0.0, "distribution": 1.0, "blend": 0.5}[goal]


def path(folder, s, model, goal):
    return folder / f"buy-{s}-{model}-{goal}"


class Panel:
    def __init__(self, base, words, names, tokens, lengths):
        self.data = (base, words, names, tokens, lengths)
        self.n = len(base)
        self.fee = prices(tokens)

    def inputs(self, start, reply=None, index=None):
        data = self.data if index is None else tuple(x[index] for x in self.data)
        if (start == 0) != (reply is None) or start not in (0, 2):
            raise ValueError("Check wave number")
        return observations(*data, prior=reply)


class Models:
    def __init__(self):
        self.fitted = {}

    @classmethod
    def load(cls, folder, names=NAMES):
        a = cls()
        for code in names:
            if code == "uncertain":
                continue
            model, goal = code.split("_")
            for s in (0, 2):
                a.fitted[s, code] = Regressor.load(model, path(folder, s, model, goal))
        return a

    def fit(self, raw, folder=None):
        for s in (0, 2):
            x = np.vstack([d["x" + str(s)] for d in raw])
            hard = np.vstack([d["hard"] for d in raw])
            soft = np.vstack([d["soft"] for d in raw])
            for goal in GOALS:
                y = hard * (1.0 - weight(goal)) + soft * weight(goal)
                target = y[:, s + 1 :] - y[:, s : s + 1]
                for model in MODELS:
                    net = Regressor(model).fit(x, target)
                    self.fitted[s, f"{model}_{goal}"] = net
                    if folder is not None:
                        net.dump(path(folder, s, model, goal))
        return self

    def response(self, name, s, x, simple):
        if name == "uncertain":
            return simple - simple[:, s : s + 1]
        y = self.fitted[s, name].predict(x)
        return np.hstack([np.zeros((len(y), s + 1)), y])


def allocate_group(fee, values, cap, next_values=None):
    """The callback can only be asked about queries where eight were paid."""
    initial = order(values, fee, cap)
    first = initial.choice
    final = first
    paid = initial.cost[-1]
    result = initial
    asked = np.array([], int)
    steps = int(paid > 0)
    if next_values is not None:
        first = np.minimum(first, 2)
        asked = np.flatnonzero(first == 2)
        if len(asked):
            wave = np.zeros_like(values)
            wave[asked] = next_values(asked)
            result = order(wave, fee, cap, first)
            final = result.choice
            paid = result.cost[-1]
            steps += int((final > first).any())
    bill = dict(
        limit=int(cap),
        tokens=int(paid),
        pairs=int(DEPTH[final].sum()),
        skip=int((final == 0).sum()),
        n=len(final),
        initial=int(DEPTH[first].sum()),
        second=int((final > first).sum()),
        waves=steps,
        solved=1 + int(len(asked) > 0),
        peak=max(initial.peak, result.peak),
        examined=initial.examined + (result.examined if len(asked) else 0),
    )
    return first, final, bill
