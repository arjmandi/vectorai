"""Vary reuse of a source without repeating any question or changing the quotation rule."""

import random
from collections import Counter, defaultdict

import numpy as np
import orjson
import torch

from .absence_archive import ROLES, render, spans, unpack
from .absence_broadcast import Broadcast, code
from .absence_live import Batch, batches
from .absence_memory import Single, codes, collect, source
from .absence_work import Fixed
from .fact_codec import RELATIONS
from .native import extension

METHODS = ("original", "native", "scores", "compact", "table", "strings")
ROLE_IDS = np.asarray([RELATIONS.index(t) for t in ROLES], "i")
SLOT = {v: k for k, v in enumerate(ROLES)}
ZERO = np.array([0], "i")


def expand(first, seed=13328):
    """The first list is unchanged. Subsequent rounds raise the minimum source coverage."""
    used = defaultdict(set)
    for x in first:
        group = used[source(x)]
        if x.property not in SLOT or x.property in group:
            raise ValueError("Check property and uniqueness")
        group.add(x.property)
    if not used:
        raise ValueError("No requests")
    rng = random.Random(seed)
    spare = {}
    for title, seen in used.items():
        labels = [v for v in ROLES if v not in seen]
        rng.shuffle(labels)
        spare[title] = labels
    yield list(first)
    for k in range(2, len(ROLES) + 1):
        next_ = [Fixed(a, b, v.pop()) for (a, b), v in spare.items() if len(v) > len(ROLES) - k]
        rng.shuffle(next_)
        yield next_
    if any(spare.values()):
        raise ArithmeticError("Incomplete coverage")


def single(data, n):
    if data == b"\0":
        return ()
    if not data or data[0] != 1:
        raise ValueError("Wrong single-property mask")
    seq, end = spans(data, 1, n)
    if end != len(data):
        raise ValueError("Unread bytes")
    return seq


def execute(x, left, right, choice, questions):
    raw = extension("absence_queries").records(x, left, right, ZERO, choice.cut, choice.many)
    return [
        render(q.sentence, single(b, len(q.sentence))) for q, b in zip(questions, raw, strict=True)
    ]


class Native(Single):
    @torch.inference_mode()
    def __call__(self, questions):
        bill = Counter()
        mapping = defaultdict(list)
        for j, q in enumerate(questions):
            mapping[source(q)].append(j)
        keys = list(mapping)
        pieces = codes(keys)
        outputs = [None] * len(questions)
        for group in batches(pieces, 4096):
            z = Batch.from_rows([pieces[i] for i in group])
            collect(bill, z)
            field = self.writer(z.ids, z.shape).numpy()
            which = []
            roles = []
            items = []
            for j, i in enumerate(group):
                for h in mapping[keys[i]]:
                    which.append(j)
                    roles.append(ROLE_IDS[SLOT[questions[h].property]])
                    items.append(h)
            x = np.ascontiguousarray(field[which, :, roles, :][:, :, None, :])
            output = execute(
                x, z.left[which], z.right[which], self.choice, [questions[i] for i in items]
            )
            for i, answer in zip(items, output, strict=True):
                outputs[i] = answer
        return outputs, [0] * len(questions), bill


class Raw(Single):
    def __init__(self, writer, choice):
        super().__init__(writer, choice)
        self.bank = {}

    @torch.inference_mode()
    def __call__(self, questions):
        bill = Counter()
        pending = list(dict.fromkeys(source(q) for q in questions if source(q) not in self.bank))
        inputs = codes(pending)
        for group in batches(inputs, 4096):
            z = Batch.from_rows([inputs[i] for i in group])
            collect(bill, z)
            scores = self.writer(z.ids, z.shape).numpy()
            for j, i in enumerate(group):
                n = z.length[j]
                a = scores[j, :n, ROLE_IDS, :].copy()
                lft = z.left[j, :n].copy()
                rgt = z.right[j, :n].copy()
                self.bank[pending[i]] = a, lft, rgt
                bill["bank_bytes"] += a.nbytes + lft.nbytes + rgt.nbytes
        pairs = [self.bank[source(q)] for q in questions]
        outputs = [None] * len(questions)
        # Sort the requested columns by length, as in the direct evaluator.
        order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][1]))
        start = 0
        while start < len(order):
            width = len(pairs[order[start]][1])
            group = order[start : start + min(128, max(1, 4096 // width))]
            sz = (len(group), width)
            left = np.zeros(sz, "i")
            right = np.zeros(sz, "i")
            x = np.zeros((*sz, 1, 2), "f")
            for j, i in enumerate(group):
                bank, lft, rgt = pairs[i]
                n = len(lft)
                x[j, :n, 0] = bank[SLOT[questions[i].property]]
                left[j, :n] = lft
                right[j, :n] = rgt
            proposals = execute(x, left, right, self.choice, [questions[i] for i in group])
            for i, v in zip(group, proposals, strict=True):
                outputs[i] = v
            start += len(group)
        return outputs, [0] * len(questions), bill


class Text(Single):
    def __init__(self, writer, choice):
        super().__init__(writer, choice)
        self.responses = {}

    @torch.inference_mode()
    def __call__(self, questions):
        bill = Counter()
        pending = list(
            dict.fromkeys(source(q) for q in questions if source(q) not in self.responses)
        )
        pieces = codes(pending)
        for group in batches(pieces, 4096):
            batch = Batch.from_rows([pieces[i] for i in group])
            collect(bill, batch)
            encoded = code(self.writer(batch.ids, batch.shape), batch, self.choice)
            for i, raw in zip(group, encoded, strict=True):
                k = pending[i]
                self.responses[k] = tuple(
                    render(k[1], t) if t else ("", ()) for t in unpack(raw, len(k[1]))
                )
        return (
            [self.responses[source(q)][SLOT[q.property]] for q in questions],
            [0] * len(questions),
            bill,
        )


def build(name, writer, choice):
    if name not in METHODS:
        raise ValueError("Unknown scheme")
    if name in ("compact", "table"):
        return Broadcast(writer, choice, name == "table")
    return {"original": Single, "native": Native, "scores": Raw, "strings": Text}[name](
        writer, choice
    )


def payload(name, obj):
    """Per-source wire size excluding the input and model, outside of the clock."""
    if name not in METHODS:
        raise ValueError("Unknown scheme")
    if name in ("original", "native"):
        return 0, "none"
    if name == "scores":
        return sum(a.nbytes for xyz in obj.bank.values() for a in xyz), "numeric"
    if name == "compact":
        return sum(map(len, obj.index.rows.values())), "binary"
    data = obj.index.rows if name == "table" else obj.responses
    return sum(len(orjson.dumps(row)) for row in data.values()), "json"
