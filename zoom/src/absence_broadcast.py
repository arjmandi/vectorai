"""Compile a fixed choice once, without the next query or knowledge of its role."""

from collections import Counter

import numpy as np
import torch

from .absence_archive import ROLES, Index, unpack
from .absence_decision import PEAK
from .absence_live import Batch, batches
from .absence_memory import codes, collect, source
from .fact_codec import RELATIONS
from .native import extension


def code(values, batch, choice):
    if choice.key != PEAK:
        raise KeyError("Require calibrated endpoint margin")
    return extension("absence_queries").records(
        values.contiguous().numpy(),
        batch.left,
        batch.right,
        np.array([RELATIONS.index(k) for k in ROLES], "i"),
        choice.cut,
        choice.many,
    )


class Broadcast:
    def __init__(self, writer, choice, expand=False):
        self.writer = writer
        self.choice = choice
        self.expand = expand
        self.index = Index({})

    @torch.inference_mode()
    def prepare(self, sources):
        bill = Counter()
        addresses = self.index.rows
        pending = list(dict.fromkeys(t for t in sources if t not in addresses))
        blocks = codes(pending)
        for group in batches(blocks, 4096):
            batch = Batch.from_rows([blocks[i] for i in group])
            collect(bill, batch)
            y = self.writer(batch.ids, batch.shape)
            raw = code(y, batch, self.choice)
            for i, blob in zip(group, raw, strict=True):
                key = pending[i]
                addresses[key] = unpack(blob, len(key[1])) if self.expand else blob
                bill["bank_bytes"] += len(blob)
        return bill

    def __call__(self, questions):
        bill = self.prepare(map(source, questions))
        return (
            [self.index.answer(q.title, q.sentence, q.property) for q in questions],
            [0] * len(questions),
            bill,
        )
