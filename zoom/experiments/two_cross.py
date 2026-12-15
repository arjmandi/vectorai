"""Hold the reader fixed when changing the actual edition. Evaluate after inference."""

import zlib
from itertools import batched

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS
from src.two_scoring import digest, grades, surface
from src.twowiki import HOME

from .common import write
from .two_load import load
from .two_titles import tasks


def records(version):
    return orjson.loads(zlib.decompress((HOME / f"answers-{version}.zlib").read_bytes()))


def full(row, field="support"):
    return frozenset(tuple(v) for v in row[field])


def score(reader, data):
    if reader == data:
        raise ValueError("This is an out-of-edition evaluation")
    model = load(reader, complete=True)[0]
    archived = records(data)
    local = np.load(HOME / f"predicted-{data}.npz")["learned"]
    earlier = np.load(HOME / f"predicted-{reader}.npz")["learned"]
    out = []
    for group in batched(tasks("dev", release=data), 256):
        answers = model.serve([q for q, _ in group], "learned", "full", 0)
        for (q, key), (answer, _) in zip(group, answers, strict=True):
            i = len(out)
            if archived[i]["q"] != q.qid or digest(full(archived[i])) != local[i]:
                raise ValueError("Misaligned evaluation")
            h = digest(answer)
            out.append(
                dict(
                    changed_vs_same_data=int(h != local[i]),
                    changed_vs_same_reader=int(h != earlier[i]),
                    **grades(surface(q), answer, key),
                )
            )
        if len(out) % 2048 == 0:
            print(reader, data, len(out), flush=True)
    if len(archived) != len(out) or len(earlier) != len(out):
        raise ValueError("Different question counts")
    frame = pd.DataFrame(out)
    frame.to_csv(RESULTS / f"twowiki_{reader}_on_{data}.csv", index=False)
    return dict(model=reader, data=data, n=len(frame), **frame.mean().to_dict())


if __name__ == "__main__":
    rows = [score("apr", "dec"), score("dec", "apr")]
    write("twowiki_cross", rows)
    print(rows)
