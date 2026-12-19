"""Causal four-letter votes, with a separate vectorized reference for auditing."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .council import proposals
from .council_routes import route
from .vantage_data import require
from .velocity_apply import QWEN, layer_bill
from .velocity_fit import DEPTHS, PLANS, Path, offers

FIXED = ("raw28", "change28", "vote28")
EARLY = ("path_teacher", "level_teacher", "local_teacher", "raw")
READERS = ("native", "tile", *FIXED, *EARLY)
QUEUED = ("tile", "change28", "vote28")
LIMIT = 28
AT = DEPTHS.index(LIMIT)
GROUP = 8


@dataclass(frozen=True)
class Election:
    gates: dict
    params: dict
    rules: dict

    def __post_init__(self):
        require(tuple(self.gates) == tuple(PLANS))
        require(all(tuple(g.stop for g in gs) == DEPTHS for gs in self.gates.values()))
        require(all(self.rules[k]["teacher"]["cut"] is not None for k in EARLY))
        require(all(self.rules[k]["teacher"]["start"] == 0 for k in EARLY[:2]))

    def rule(self, name):
        return self.rules[name]["teacher"]

    def foretell(self, j, pair, history):
        z = np.stack([self.gates[k][j].score(pair, history) for k in PLANS], axis=1)
        require(z.shape == (len(history), len(PLANS), 4))
        return z

    def fixed(self, name, pair, history):
        require(history.shape[1:] == (LIMIT, 4))
        if name == "change28":
            return self.gates["change"][AT].score(pair, history).argmax(1)
        require(name == "vote28")
        z = self.foretell(AT, pair, history)
        return step(z, self.params, "local_human", AT)[0]

    def replay(self, prefix, lengths, arrays):
        p = Path(0, prefix, np.asarray(lengths), **arrays)
        x = dict(
            unit=layer_bill(p),
            teacher=p.final.argmax(1),
            human=np.zeros(len(lengths), int),
            hard=np.zeros(len(lengths), bool),
        )
        field = np.stack([offers(p, gates).logits for gates in self.gates.values()], axis=2)
        voters = {v.name: v for v in proposals(field, self.params, self.gates)}
        out = {}
        for k, s in (("native", p.final), ("tile", p.small[:, -1])):
            out[k] = (s.argmax(1), np.full(len(lengths), QWEN.layers, int))
        for k, method in zip(FIXED, ("raw", "change", "local_human"), strict=True):
            out[k] = (voters[method].answer[:, AT], np.full(len(lengths), LIMIT, int))
        for k in EARLY:
            at, _ = route(x, voters[k], **self.rule(k))
            z = np.column_stack([voters[k].answer, x["teacher"]])
            out[k] = z[np.arange(len(at)), at], np.asarray((*DEPTHS, QWEN.layers))[at]
        return out


def step(z, params, mode, j, last=None, accrued=None):
    """Use only the seven forecasts purchased by this point."""
    require(z.ndim == 3 and z.shape[1:] == (len(PLANS), 4) and np.isfinite(z).all())
    family = mode.split("_")[0]
    require(family in ("local", "level", "path"))
    u = z / params["scale"][j][None, :, None]
    top = u.argmax(-1)
    votes = top[..., None] == np.arange(4)
    other = np.where(votes, -np.inf, u).max(axis=-1, keepdims=True)
    margin = u - np.where(votes, other, u.max(axis=-1, keepdims=True))
    s = np.concatenate((u, margin, votes), axis=1).transpose(0, 2, 1)
    x = np.concatenate([s, np.broadcast_to(np.eye(4), (len(z), 4, 4))], axis=2)
    x -= x.mean(axis=1, keepdims=True)
    if family == "path":
        require((last is None) == (j == 0))
        data = np.concatenate([x, x - (x if last is None else last)], axis=2)
    else:
        data = x
    values = np.einsum("ndk,k->nd", data, params[mode][j])
    if family != "local" and j:
        require(accrued is not None)
        values += accrued
    valid = votes.any(axis=1)
    answer = np.where(valid, values, -np.inf).argmax(1)
    marked = answer[:, None] == np.arange(4)
    gap = values[np.arange(len(z)), answer] - logsumexp(np.where(marked, -np.inf, values), axis=1)
    require(np.isfinite(gap).all())
    return answer, gap, x, values
