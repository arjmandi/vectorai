"""String-to-chapter service, with the original decision table and prefix rules."""

import numpy as np

from .corroborate import stem
from .glide import decode
from .glimpse_read import DIRECT, STAGES
from .native import extension
from .portrait import ensure


class Fast:
    def __init__(self, book, method, model, policies):
        if method in STAGES:
            a, mode = STAGES[method]
            ensure(model is not None and model.shape == (5, 2, mode - a))
            coef = np.ascontiguousarray(model, dtype=np.float64)
        else:
            mode = DIRECT.index(method)
            ensure(model is None)
            coef = np.empty(0)
        self.rules = {k: decode(v) for k, v in policies.items()}
        self.rules["full"] = np.full(4, np.inf)
        self.engine = extension("glide_fast").Service(
            book.length, book.ptr, book.chapter, book.prior, book.data, mode, book.index, stem, coef
        )

    def serve(self, text, task):
        return self.engine.serve(text, self.rules[task])

    def profile(self, text, task):
        return self.engine.profile(text, self.rules[task])
