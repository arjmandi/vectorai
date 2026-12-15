"""Independent marker, punctuation and length conventions for two ColBERT releases."""

import string
from pathlib import Path

import numpy as np


class Pieces:
    def __init__(self, path):
        from tokenizers import Tokenizer

        self.tokenizer = tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        check = ("[unused0]", "[unused1]", "[CLS]", "[SEP]", "[MASK]")
        if [tok.token_to_id(t) for t in check] != [1, 2, 101, 102, 103]:
            raise ValueError("Check WordPiece vocabulary and role markers")
        self.drop = {tok.token_to_id(t) for t in string.punctuation}
        if None in self.drop or len(self.drop) != len(string.punctuation):
            raise ValueError("Check punctuation tokens")

    def codes(self, src, document):
        if len(src) < 2 or src[0] != 101 or src[-1] != 102:
            raise ValueError("Check boundary markers")
        if document:
            ids = [101, 2, *(k for k in src[1:-1][:297] if k not in self.drop), 102]
        else:
            ids = [101, 1, *src[1:-1][:29], 102]
            ids += [103] * (32 - len(ids))
        return ids, len(src) + 1 > (300 if document else 32)

    def many(self, texts, document=True):
        if not len(texts):
            raise ValueError("Empty batch")
        seq = []
        lengths = [0]
        clipped = 0
        for row in self.tokenizer.encode_batch(texts):
            ids, extra = self.codes(row.ids, document)
            seq.extend(ids)
            lengths.append(len(seq))
            clipped += extra
        if not seq or min(seq) < 0 or max(seq) >= 30522:
            raise ValueError("Out of range")
        return np.asarray(seq, "<u2"), np.asarray(lengths, "<i8"), clipped
