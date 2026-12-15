"""Document-only tokens for [CLS] query [SEP] document [SEP] review pairs."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Tape:
    ids: np.ndarray
    offsets: np.ndarray
    original: np.ndarray
    start: int
    end: int

    @classmethod
    def write(cls, tokenizer, documents, destination):
        tokenizer.no_padding()
        tokenizer.no_truncation()
        start, end = tokenizer.token_to_id("[CLS]"), tokenizer.token_to_id("[SEP]")
        if start is None or end is None or not len(documents):
            raise ValueError("Check tokenizer and document collection")
        chunks = []
        lengths = []
        for k in range(0, len(documents), 256):
            seq = tokenizer.encode_batch(documents[k : k + 256], add_special_tokens=False)
            lengths.extend(len(x.ids) for x in seq)
            # Tokens beyond 381 can never enter a 384-token pair.
            chunks.extend(np.asarray(x.ids[:381], "i") for x in seq)
        ids = np.concatenate(chunks)
        offsets = np.r_[0, np.minimum(lengths, 381).cumsum()].astype("i8")
        np.savez(
            destination,
            ids=ids,
            offsets=offsets,
            original=np.array(lengths, "i"),
            boundary=[start, end],
        )

    @classmethod
    def open(cls, path):
        with np.load(path, allow_pickle=False) as t:
            ids, offsets = t["ids"], t["offsets"]
            a, b = t["boundary"]
            original = t["original"]
        if (
            len(offsets) < 2
            or not np.array_equal(np.minimum(original, 381), np.diff(offsets))
            or offsets[0] != 0
            or offsets[-1] != len(ids)
            or (np.diff(offsets) < 0).any()
            or (np.diff(offsets) > 381).any()
        ):
            raise ValueError("Invalid source offsets")
        return cls(ids, offsets, original, int(a), int(b))

    def ask(self, tokenizer, questions, addresses):
        if (
            tokenizer.token_to_id("[CLS]") != self.start
            or tokenizer.token_to_id("[SEP]") != self.end
        ):
            raise ValueError("Tokenizer mismatch")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        z = [
            np.asarray(x.ids, "i")
            for x in tokenizer.encode_batch(questions, add_special_tokens=False)
        ]
        a = np.asarray(addresses)
        if (
            a.ndim != 2
            or len(z) != len(a)
            or not a.size
            or a.dtype.kind not in "ui"
            or a.min() < 0
            or a.max() >= len(self.offsets) - 1
        ):
            raise ValueError("Bad addresses")
        n = np.array(list(map(len, z)))[:, None]
        price = np.minimum(384, 3 + n + np.diff(self.offsets)[a]).astype("i")
        return Pairs(self, z, a, price)


@dataclass
class Pairs:
    source: Tape
    q: list
    names: np.ndarray
    prices: np.ndarray

    def row(self, i, j):
        doc = self.names[i, j]
        a = self.source.offsets[doc]
        n, m = len(self.q[i]), int(self.source.original[doc])
        if n + m > 381:
            # Standard longest-first uses the original longer sequence for the odd unit.
            if n <= m:
                n = min(n, 190)
                m = 381 - n
            else:
                m = min(m, 190)
                n = 381 - m
        tokens = np.empty(self.prices[i, j], "i")
        tokens[0] = self.source.start
        tokens[1 : 1 + n] = self.q[i][:n]
        tokens[1 + n] = self.source.end
        tokens[2 + n : -1] = self.source.ids[a : a + m]
        tokens[-1] = self.source.end
        return tokens
