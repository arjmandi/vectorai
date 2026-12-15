"""Literal quotation service. The reader only receives requests, model weights and prices."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from .absence_decision import propose
from .absence_model import HALTS
from .absence_policy import WAYS, Gate, features, stage_one, stage_two, together
from .fact_codec import encode


def reply(offer, text, choice):
    if offer.score(choice.key) <= choice.cut:
        return "", ()
    spans = offer.spans(choice.many)
    last = -1
    pieces = []
    for a, b in spans:
        if not (last <= a < b <= len(text) and a >= 0):
            raise ValueError("Invalid source coordinates")
        pieces.append(text[a:b])
        last = b
    return " ".join(pieces), spans


def batches(rows, capacity, maximum=128):
    """Sort within a request block only. Take the longest available rows first."""
    if capacity < 1 or maximum < 1:
        raise ValueError("Invalid capacity")
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i].ids))
    a = 0
    while a < len(order):
        size = min(maximum, max(1, capacity // len(rows[order[a]].ids)))
        yield order[a : a + size]
        a += size


@dataclass
class Batch:
    ids: torch.Tensor
    shape: torch.Tensor
    left: np.ndarray
    right: np.ndarray
    length: np.ndarray

    @classmethod
    def from_rows(cls, parts):
        lengths = np.array([len(p.ids) for p in parts], np.int64)
        n = len(parts), int(lengths.max())
        idx, pos = np.zeros(n, "l"), np.zeros(n, "l")
        left, right = np.zeros(n, "i"), np.zeros(n, "i")
        for i, p in enumerate(parts):
            s = slice(0, lengths[i])
            idx[i, s], pos[i, s], left[i, s], right[i, s] = p.ids, p.shape, p.left, p.right
        return cls(torch.from_numpy(idx), torch.from_numpy(pos), left, right, lengths)

    def decode(self, y, indices):
        n = y.shape[1]
        return propose(
            y.numpy(),
            self.shape.numpy()[indices, :n] >= 3,
            self.left[indices, :n],
            self.right[indices, :n],
        )


@dataclass(frozen=True)
class Plan:
    rule: str
    head: str = "flow"
    price: float = 0.0

    def __post_init__(self):
        if self.rule not in (*HALTS, "frozen", *WAYS):
            raise KeyError(self.rule)
        if self.head not in ("flow", "linear") or not np.isfinite(self.price):
            raise ValueError("Invalid pricing")

    def stopping_points(self):
        if self.rule in HALTS or self.rule == "frozen":
            return {
                1
                if self.rule.startswith("early")
                else 2
                if self.rule.startswith("mid")
                else 3: self.rule
            }
        return {
            i: tag
            for i, tag in enumerate(("early_" + self.head, "mid_" + self.head, "many"), 1)
            if not ((self.rule == "middle" and i == 1) or (self.rule == "direct" and i == 2))
        }


def cutoffs(rule, gate, current, q, lengths, decision, prev, layer):
    w = lengths.astype(float) / 64
    x = features(decision, current, q, lengths)
    if layer == 1:
        p = None if rule == "confidence" else Gate.prediction(gate.first, x)
        return stage_one(p, x[:, 0], rule, w), x
    if rule == "confidence":
        p = None
    elif rule == "middle":
        p = Gate.prediction(gate.skip, x)
    else:
        z = together(prev[0], x, prev[1], current)
        p = Gate.prediction(gate.second, z)
    return stage_two(p, x[:, 0], rule, w), x


class Reader:
    def __init__(self, model, choices, plan, gate=None, capacity=4096):
        self.model = model
        self.choices = choices
        self.plan = plan
        self.gate = gate
        self.capacity = capacity
        self.points = plan.stopping_points()
        if not set(self.points.values()) <= set(choices):
            raise KeyError("Missing threshold")

    def run(self, batch, questions, bill):
        active = np.arange(len(questions))
        answers = [None] * len(questions)
        levels = np.zeros(len(questions), "B")
        visible = batch.shape != 0
        x = self.model.start(batch.ids, batch.shape)
        prev = None
        for layer in (1, 2, 3):
            lengths = batch.length[active]
            bill["visits"] += len(active)
            bill["tokens"] += int(lengths.sum())
            bill["padded"] += int(visible.numel())
            bill["batches"] += 1
            if layer == 2:
                x = self.model.middle(x, visible)
            if layer not in self.points:
                continue
            method = self.points[layer]
            reader = "ends" if method == "frozen" else method
            choice = self.choices[method]
            scores = self.model.answer(reader, x, visible)
            offers = batch.decode(scores, active)
            bill["readouts"] += len(offers)
            if layer == 3 or len(self.points) == 1:
                more = np.zeros(len(active), bool)
            else:
                q = [questions[i] for i in active]
                cut, state = cutoffs(
                    self.plan.rule, self.gate, offers, q, lengths, choice, prev, layer
                )
                more = cut > self.plan.price
                if layer == 1 and 2 in self.points:
                    prev = state[more], [v for v, f in zip(offers, more, strict=True) if f]
            for j in np.flatnonzero(~more):
                i = active[j]
                answers[i] = reply(offers[j], questions[i].sentence, choice)
                levels[i] = layer
            if not more.any():
                break
            if more.all():
                continue
            active = active[more]
            allowed = int(batch.length[active].max())
            ids = torch.from_numpy(np.flatnonzero(more))
            x = x.index_select(0, ids)[:, :allowed].contiguous()
            visible = visible.index_select(0, ids)[:, :allowed].contiguous()
        if not levels.all():
            raise ArithmeticError("Unreturned answers")
        return answers, levels

    @torch.inference_mode()
    def __call__(self, questions):
        code = [encode(q.question, (q.sentence,)) for q in questions]
        answers = [None] * len(code)
        layers = np.zeros(len(code), "B")
        bill = Counter(available=3 * sum(len(r.ids) for r in code))
        for ids in batches(code, self.capacity):
            batch = Batch.from_rows([code[i] for i in ids])
            a, d = self.run(batch, [questions[i] for i in ids], bill)
            for i, result in zip(ids, a, strict=True):
                answers[i] = result
            layers[ids] = d
        return answers, layers, bill
