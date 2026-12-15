"""Fresh six-layer reads of one block of raw questions."""

import numpy as np
import torch

from .absence_live import Batch, batches, reply
from .fact_codec import encode
from .half import BLOCKS


class Quote:
    def __init__(self, model, choice, capacity=4096):
        self.model = model
        self.choice = choice
        self.capacity = capacity

    @torch.inference_mode()
    def __call__(self, requests):
        rows = [encode(q.question, (q.sentence,)) for q in requests]
        answers = [None] * len(rows)
        tokens = sum(len(r.ids) for r in rows)
        padded = calls = 0
        for indices in batches(rows, self.capacity):
            batch = Batch.from_rows([rows[i] for i in indices])
            padded += batch.ids.numel()
            calls += 1
            y = self.model(batch.ids, batch.shape)
            chosen = batch.decode(y, np.arange(len(indices)))
            for i, record in zip(indices, chosen, strict=True):
                answers[i] = reply(record, requests[i].sentence, self.choice)
        if any(a is None for a in answers):
            raise ArithmeticError("Missing quote")
        length = len(BLOCKS)
        return (
            answers,
            np.full(len(rows), length, np.uint8),
            dict(
                useful=length * tokens,
                padded=length * padded,
                available=2 * length * tokens,
                calls=calls,
                readouts=len(rows),
            ),
        )
