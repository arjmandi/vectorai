"""Evaluate the fixed QA head independently of every other prompt."""

import numpy as np
from relation_head import Head


class Individual(Head):
    def spans(self, tok, ids, questions):
        if not len(questions):
            return np.empty((0, 2), int)
        run = super().spans
        out = np.concatenate([run(tok, ids, [q]) for q in questions])
        starts = {}
        for i, prompt in enumerate(questions):
            first = starts.setdefault(prompt, i)
            if not np.array_equal(out[first], out[i]):
                raise ValueError("Identical prompts yielded different positions")
        return out


def bundle(assets):
    return (*assets, Individual(assets[0]))
