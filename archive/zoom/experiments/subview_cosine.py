"""Independent semantic similarity after references have been unlocked and scored."""

import sys
import time

import numpy as np
import orjson
import torch

from .article_cosine import Independent
from .common import write
from .ladder_views import LEVELS
from .subview_grade import text_file, verify


def run(group):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    names = verify(group)
    model = Independent()
    rows = []
    work = []
    start = time.perf_counter()
    for part in names:
        data = orjson.loads(text_file(part).read_bytes())
        for lo in range(0, len(data), 16):
            bank = {}
            pairs = []
            for item in data[lo : lo + 16]:
                gold = [bank.setdefault(t, len(bank)) for t in item["targets"]]
                for method, offer in item["texts"].items():
                    addr = [bank.setdefault(t, len(bank)) for t in offer]
                    pairs.append((item["id"], method, gold, addr))
            x, extra = model.embed(list(bank))
            for ident, method, a, b in pairs:
                result = np.sum(x[a] * x[b], axis=1)
                rows.append(
                    dict(
                        part=part,
                        id=ident,
                        method=method,
                        macro=np.mean(result),
                        **dict(zip(LEVELS, result, strict=True)),
                    )
                )
            work.append(
                dict(
                    part=part,
                    begin=lo,
                    offers=len(pairs),
                    strings=len(bank),
                    extra=extra,
                    elapsed=time.perf_counter() - start,
                )
            )
            if lo % 80 == 0:
                print(
                    part,
                    lo,
                    len(bank),
                    len(rows),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        write("subview_cosine_" + group, rows)
        write("subview_vectors_" + group, work)
    print(group, len(rows), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
