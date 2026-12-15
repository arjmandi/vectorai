"""A streaming set of batches with a hard token-layer limit and no unpaid forward pass."""

from collections import Counter

import numpy as np
import torch

from .absence_cap import extra
from .absence_live import Batch, batches, reply
from .absence_policy import Gate, features, together
from .fact_codec import encode


class Capped:
    def __init__(self, model, choices, gate, head, allocation, capacity=4096):
        self.model = model
        self.choices = choices
        self.gate = gate
        self.head = head
        self.allocation = allocation
        self.capacity = capacity

    @torch.inference_mode()
    def __call__(self, questions):
        if not len(questions):
            raise ValueError("A service needs requests")
        records = [encode(q.question, (q.sentence,)) for q in questions]
        lengths = np.array([len(row.ids) for row in records], "l")
        n = len(records)
        rule = self.allocation.name
        bill = Counter(available=3 * int(lengths.sum()))
        outputs = [None] * n
        levels = np.zeros(n, "B")
        kept = [None] * n
        active = np.arange(n)
        limit = extra(lengths, self.allocation.budget)
        left = limit
        prev = None
        for stage, tag in enumerate(("early_" + self.head, "mid_" + self.head, "many"), 1):
            if not len(active):
                break
            quotes = [None] * len(active)
            section = [records[i] for i in active]
            skip = stage == 2 and rule == "direct"
            for part in batches(section, self.capacity):
                idx = active[part]
                batch = Batch.from_rows([section[j] for j in part])
                visible = batch.shape != 0
                bill["visits"] += len(part)
                bill["batches"] += 1
                bill["tokens"] += int(batch.length.sum())
                bill["padded"] += int(batch.ids.numel())
                if stage == 1:
                    states = self.model.start(batch.ids, batch.shape)
                else:
                    states = torch.nn.utils.rnn.pad_sequence(
                        [kept[i] for i in idx], batch_first=True
                    )
                    if stage == 2:
                        states = self.model.middle(states, visible)
                if stage < 3:
                    for j, i in enumerate(idx):
                        kept[i] = states[j, : lengths[i]]
                if skip:
                    continue
                z = self.model.answer(tag, states, visible)
                offers = batch.decode(z, np.arange(len(idx)))
                bill["readouts"] += len(part)
                for j, o in zip(part, offers, strict=True):
                    quotes[j] = o
            if skip:
                if int(lengths[active].sum()) > left:
                    raise ArithmeticError("Overdrawn direct read")
                continue
            decision = self.choices[tag]
            if stage == 3:
                next_ = np.zeros(len(active), bool)
            else:
                q = [questions[i] for i in active]
                cost = lengths[active]
                x = features(decision, quotes, q, cost)
                if stage == 1:
                    scores = None if rule == "confidence" else Gate.prediction(self.gate.first, x)
                    next_, left = self.allocation.first(scores, x[:, 0], cost)
                    if rule not in ("confidence", "direct"):
                        prev = x[next_], [quotes[i] for i in np.flatnonzero(next_)]
                else:
                    scores = None
                    if rule != "confidence":
                        more = together(prev[0], x, prev[1], quotes)
                        scores = Gate.prediction(self.gate.second, more)
                    next_ = self.allocation.second(scores, x[:, 0], cost, left)
            for k in np.flatnonzero(~next_):
                i = active[k]
                outputs[i] = reply(quotes[k], questions[i].sentence, decision)
                levels[i] = stage
                kept[i] = None
            active = active[next_]
        if (
            not levels.all()
            or bill["tokens"] != levels @ lengths
            or bill["tokens"] > lengths.sum() + limit
        ):
            raise ArithmeticError("Charged work did not match delivered depth")
        return outputs, levels, bill
