"""Switch from a projected vocabulary to the original chapter reader at the end."""

import numpy as np

from .corroborate import stem
from .glide import decode
from .glimpse_read import DIRECT, STAGES
from .glint import METHODS, visible
from .native import extension
from .portrait import ensure


class Service:
    def __init__(self, book, family, view, full, early, limits):
        ensure(family in METHODS)
        mode = STAGES[family][1] if family in STAGES else DIRECT.index(family)
        ensure((mode < 4) == (early is None))
        self.handle = extension("glint").Cascade(
            book.length,
            book.ptr,
            book.chapter,
            book.prior,
            book.data,
            mode,
            book.index,
            stem,
            np.ascontiguousarray(full, dtype=np.float64),
            np.ascontiguousarray(early, dtype=np.float64) if early is not None else np.empty(0),
            visible(book, view).astype(np.uint8),
        )
        self.limits = decode(limits)

    def serve(self, text):
        return self.handle.serve(text, self.limits)
