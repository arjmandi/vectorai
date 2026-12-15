"""A question-independent view of an article and its reversible token boundaries."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from tokenizers import Tokenizer

from .data import CACHE

RELATIONS = (
    "award received",
    "cause of death",
    "child",
    "composer",
    "country",
    "country of citizenship",
    "country of origin",
    "creator",
    "date of birth",
    "date of death",
    "director",
    "doctoral advisor",
    "editor",
    "educated at",
    "employer",
    "father",
    "founded by",
    "has part",
    "inception",
    "manufacturer",
    "mother",
    "occupation",
    "performer",
    "place of birth",
    "place of burial",
    "place of death",
    "place of detention",
    "presenter",
    "producer",
    "publication date",
    "publisher",
    "sibling",
    "spouse",
    "student of",
)


@cache
def tokenizer():
    model = Tokenizer.from_file(str(CACHE / "msmarco" / "tokenizer.json"))
    model.no_truncation()
    model.no_padding()
    if [model.token_to_id(w) for w in ("[PAD]", "[CLS]", "[SEP]")] != [0, 101, 102]:
        raise ValueError("Check tokenizer")
    return model


def kind(text, a, b):
    # 0 padding, 1 title, 2 separator, 3..10 body with case, digit and word boundary bits
    return (
        3
        + int(text[a].isupper())
        + 2 * int(text[a].isdigit())
        + 4 * int(a > 0 and text[a - 1].isalnum())
    )


@dataclass(frozen=True)
class Coordinates:
    ids: np.ndarray
    shape: np.ndarray
    line: np.ndarray
    left: np.ndarray
    right: np.ndarray

    def labels(self, fields):
        out = set()
        found = dropped = imprecise = 0
        for r, group in fields.items():
            for j, a, b in group[0][0]:
                where = np.flatnonzero((self.line == j) & (self.left < b) & (a < self.right))
                if not len(where) or self.right[where[-1]] < b:
                    dropped += 1
                    continue
                i, h = where[0], where[-1]
                imprecise += int(self.left[i] != a or self.right[h] != b)
                out.add((RELATIONS.index(r), int(i), int(h)))
                found += 1
        return sorted(out), found, dropped, imprecise

    def extract(self, lines, i, j):
        if not (0 <= i <= j < len(self.ids)) or self.line[i] < 0 or self.line[i] != self.line[j]:
            raise ValueError("Select an intact source interval")
        k = int(self.line[i])
        start, end = int(self.left[i]), int(self.right[j])
        text = lines[k]
        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid source coordinates")
        return k, start, end, text[start:end]


def encode(title, lines, limit=512, tok=None):
    if not 8 <= limit <= 512:
        raise ValueError("Invalid article budget")
    tok = tokenizer() if tok is None else tok
    name, *contents = tok.encode_batch([title, *lines], add_special_tokens=False)
    ids = [101, *name.ids[: min(40, limit - 5)], 102]
    shape = [1] * len(ids)
    line = [-1] * len(ids)
    left = [0] * len(ids)
    right = [0] * len(ids)
    for j, (s, part) in enumerate(zip(lines, contents, strict=True)):
        if len(ids) >= limit - 1:
            break
        for w, (a, b) in zip(part.ids, part.offsets, strict=True):
            if len(ids) >= limit - 1:
                break
            if not (0 <= a < b <= len(s)):
                raise ValueError("Empty subword")
            ids.append(w)
            shape.append(kind(s, a, b))
            line.append(j)
            left.append(a)
            right.append(b)
        ids.append(102)
        shape.append(2)
        line.append(-1)
        left.append(0)
        right.append(0)
    return Coordinates(
        np.asarray(ids, "H"),
        np.asarray(shape, "B"),
        np.asarray(line, "h"),
        np.asarray(left, "i"),
        np.asarray(right, "i"),
    )
