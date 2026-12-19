"""Freeze a partition of every remaining eligible question. No selection by treatment."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS, key
from src.turns import COSTS, unfold

from .common import write
from .finish_read import TEST, path
from .hop_data import titles
from .hop_eval import Evidence, records
from .turn_inputs import answers
from .volume_data import full


def draw():
    good = {q for q, a in answers().items() if a and a.strip()}
    earlier = pd.concat(
        [pd.read_csv(RESULTS / (name + "_panel.csv")) for name in ("turn", "brief")],
        ignore_index=True,
    )
    old = set(earlier.item)
    keys = set(earlier.question)
    rows = []
    rng = np.random.default_rng(90733)
    for j in [16, *TEST]:
        x, y = records(j, "volume")
        e = Evidence(x, y)
        cases = []
        for h in range(1, 5):
            ix = [
                i
                for i, q in enumerate(x["questions"])
                if q in good and e.aligned[i] and e.hops[i] == h
            ]
            ix.sort(key=lambda i: key("vectorai-turn-1\n" + x["questions"][i]))
            seen = set(earlier[(earlier.book == j) & (earlier.hop == h)]["index"])
            upto = 4 if j == 16 else 6
            assert set(ix[:upto]) == seen
            rest = ix[upto : upto + 2] if j == 16 else ix[upto:]
            for rank, i in enumerate(rest, start=upto + 1):
                item = j * 100000 + i
                digest = key(x["questions"][i])
                if item in old or digest in keys:
                    raise ValueError("Repeated question")
                old.add(item)
                keys.add(digest)
                cases.append(dict(book=j, index=i, item=item, question=digest, hop=h, rank=rank))
        for order, k in enumerate(rng.permutation(len(cases))):
            rows.append(dict(**cases[k], order=order, batch=order // 32))
    panel = pd.DataFrame(rows)
    held = panel[panel.book != 16]
    assert len(held) == 1366 and held.book.nunique() == 19 and len(panel) == 1374
    old = earlier[earlier.book != 16]
    assert len(old) == 456 and len(set(old.item)) == len(old)
    write("finish_panel", rows)
    print(held.groupby("hop")["item"].size(), len(held), flush=True)


def frame(j):
    data = pd.read_csv(RESULTS / "finish_panel.csv")
    v = data[data.book == j].sort_values("order").reset_index(drop=True)
    if not len(v) or len(set(v["index"])) != len(v):
        raise ValueError("Missing or repeated question")
    return v


def previous(j, x):
    if j in titles("val") and j != 16:
        return np.arange(len(x["questions"]))
    a = frame(j)
    idx = a["index"].to_numpy()
    assert [key(x["questions"][i]) for i in idx] == list(a.question)
    return idx


def catalog(j):
    """The public addresses, screens and question text. No marks or answers."""
    x = full(j)
    items = previous(j, x)
    with np.load(path(j)) as v:
        ids = v["ids"][items]
        mask = v["mask"][items]
    result = []
    for i, groups in zip(items, unfold(ids, mask), strict=True):
        levels = []
        prior = ()
        for v, cap in zip(groups, COSTS, strict=True):
            prior += tuple(sorted(v))
            assert sum(len(x["docs"][k].split()) for k in prior) <= cap
            levels.append(prior)
        result.append((int(i), tuple(levels)))
    return x, result


def names():
    return pd.read_csv(RESULTS / "hop_inventory.csv").set_index("book").title.to_dict()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise ValueError("All cases are fixed")
    draw()
