"""Separate excerpts from claimed prose. Preserve coordinates into the immutable source."""

import json
import re
import sys

import numpy as np

from .accounts_data import HOME, books

P = HOME / "phrases"


def tokens(d):
    positions = [m.span() for m in re.finditer(r"\S+", d.body)]
    assert len(positions) == d.words.sum()
    return positions


def expose(d, ids, spans=None):
    if spans is None:
        spans = tokens(d)
    ids = np.asarray(ids, dtype=int)
    if ids.ndim != 1 or (ids < 0).any() or (ids >= len(spans)).any() or (np.diff(ids) <= 0).any():
        raise ValueError("Invalid addresses")
    if len(ids) == 0:
        return []
    out = []
    for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
        a, b = spans[run[0]][0], spans[run[-1]][1]
        text = d.body[a:b]
        assert len(text.split()) == len(run)
        out.append(dict(start=a, end=b, text=text))
    return out


if __name__ == "__main__":
    P.mkdir(exist_ok=True)
    for part in sys.argv[1:]:
        data = [dict(terms=d.body.split(), ends=d.words.cumsum().tolist()) for d in books(part)]
        (P / (part + ".json")).write_text(json.dumps(data, ensure_ascii=False))
        print(part, len(data), sum(len(x["terms"]) for x in data))
