"""Static WordPiece means from the 1,024-wide Bekko release."""

from pathlib import Path

import numpy as np

from .native import extension
from .static_tables import normalize


def average(weights, ids, width):
    if (
        weights.ndim != 2
        or weights.dtype != np.float16
        or not weights.flags.c_contiguous
        or not 1 <= width <= weights.shape[1]
    ):
        raise ValueError("Check contiguous half table and truncation")
    offsets = np.r_[0, np.cumsum([len(x) for x in ids], dtype="i8")]
    if offsets[-1] > 2**31 - 1:
        raise ValueError("Too many tokens in this batch")
    values = np.fromiter((i for row in ids for i in row), "i", count=offsets[-1])
    return extension("mean16").mean(weights.view("u2"), offsets.astype("i"), values, width)


class Bekko:
    def __init__(self, path):
        from safetensors import safe_open
        from tokenizers import Tokenizer

        p = Path(path)
        self.t = Tokenizer.from_file(str(p / "tokenizer.json"))
        self.t.no_padding()
        self.t.enable_truncation(max_length=32768)
        # Keep the mmap-backed CPU view rather than materializing a second, wider table.
        with safe_open(str(p / "model.safetensors"), framework="pt", device="cpu") as f:
            self.weights = f.get_tensor("embedding.weight").numpy()
        if self.weights.shape != (self.t.get_vocab_size(), 1024):
            raise ValueError("Wrong Bekko table")
        extension("mean16")

    def tokens(self, texts):
        return [r.ids for r in self.t.encode_batch(texts, add_special_tokens=False)]

    def encode(self, texts, width=1024, chunk=512):
        if not len(texts) or chunk < 1:
            raise ValueError("Empty texts or block")
        y = np.empty((len(texts), width), "f")
        for a in range(0, len(y), chunk):
            block = self.tokens(texts[a : a + chunk])
            y[a : a + chunk] = normalize(average(self.weights, block, width))
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite mean")
        return y
