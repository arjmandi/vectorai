import sys
import time

import numpy as np

from src.data import squad
from src.net import CACHE, Net


def run(name, splits):
    enc = Net(name)
    for split in splits:
        t = time.perf_counter()
        data = squad(split)
        for tag, texts in [("docs", data.docs), ("queries", data.queries)]:
            p = CACHE / f"{split}-{name}-{tag}.npy"
            if p.exists():
                continue
            u = time.perf_counter()
            values = enc.embed(texts, query=tag == "queries", limit=384, batch=64)
            assert np.isfinite(values).all()
            print(split, tag, values.shape, "s", round(time.perf_counter() - u, 3), flush=True)
            np.save(p, values)
        print(split, "finished", time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
