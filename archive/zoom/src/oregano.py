"""Training targets with separate roles for the first start and final end of each answer."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .almond import HOME
from .almond_fit import WIDTH, example, indices
from .almond_inputs import paths, reopen
from .guten import check
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

ARMS = ("direct", "structured")
ROLES = ("first", "last", "later", "earlier")
K = 6
CAP = 30
SIZE = 4 + K + 1
WEIGHTS = ("direct", "structured", "complete", "role", "count")


def model_path(mode, pilot=False):
    check(mode in ARMS)
    return HOME / ("oregano-" + mode + ("-pilot" if pilot else "") + ".safetensors")


@dataclass
class Entry:
    ids: np.ndarray
    side: np.ndarray
    valid: np.ndarray
    mask: np.ndarray
    target: np.ndarray
    k: np.ndarray
    n: int
    shared: int

    @property
    def size(self):
        return self.ids.shape[1]


def roles(pairs, size):
    z = np.zeros((size, 4), bool)
    n = len(pairs)
    if n == 0:
        return z
    start, end = np.asarray(pairs).T
    check(
        n <= K
        and np.all(start <= end)
        and np.all(start[1:] > end[:-1])
        and start[0] > 0
        and end[-1] < size
        and (end - start < CAP).all()
    )
    z[start[0], 0] = True
    z[end[-1], 1] = True
    z[start[1:], 2] = True
    z[end[:-1], 3] = True
    check(z.sum() == 2 * n)
    return z


def inputs(x, y, ptr, j, e):
    train = not x["hold"][j]
    idx = indices(*x["ptr"][j : j + 2], y["flag"], train)
    count = int(y["tag"][j, 2])
    check(e is not None and len(idx) == e.n and (train or not e.swapped))
    mask = e.count > 0
    k = np.zeros(WIDTH, "i")
    gold = np.zeros((*e.ids.shape, 4), bool)
    c = Counter(
        n=1,
        crops=e.n,
        pieces=int(e.valid.sum()) - WIDTH + e.n,
        shared=e.shared,
        positive=int(e.local.any()),
        positions=int(mask[:, :, 0].sum()),
        swapped=e.swapped,
        single=int(count == 1),
        multiple=int(count > 1),
        complete=int(y["flag"][idx, 2].any()),
    )
    reason = "empty"
    for r, i in enumerate(idx):
        if not y["flag"][i, 2]:
            continue
        rows = y["span"][ptr[i] : ptr[i + 1]]
        check(count == len(rows) > 0 and np.array_equal(rows[:, 1], np.arange(count)))
        a, b = rows[:, 2:].T
        check((e.local[r, a, 0] & e.local[r, b, 1]).all() and (a <= b).all())
        if count > K:
            reason = "excess"
        elif (a[1:] <= b[:-1]).any():
            reason = "overlap"
        elif (b - a >= CAP).any():
            reason = "length"
        else:
            k[r] = count
            gold[r] = roles(rows[:, 2:], e.size)
    check(not (gold & ~mask[:, :, [0, 1, 0, 1]]).any())
    c.update(
        supported=int(k.max() > 0),
        lists=int(k.max() > 1),
        copies=int((k > 0).sum()),
        list_crops=int((k > 1).sum()),
        components=int(k.sum()),
    )
    if c["complete"] and not k.max():
        check(reason != "empty")
        c[reason] += 1
    return Entry(e.ids, e.side, e.valid, mask, gold, k, e.n, e.shared), c


def dataset():
    check_seals(
        "OREGANO-PLAN", "OREGANO-DATA", "ALMOND-INPUTS", "ALMOND-INPUT-CODE", "ALMOND-FIT-PLAN"
    )
    groups = ([], [])
    stats = (Counter(), Counter())
    for row in table("almond_panel"):
        k = row["shard"]
        check(digest(paths(k)[2]) == row["receipt"])
        x, y, d = reopen(k)
        check(all(str(v) == row[t] for t, v in d["panel"].items()))
        ptr = y["span"][:, 0].searchsorted(np.arange(len(y["flag"]) + 1))
        check((np.diff(ptr) == y["flag"][:, 1]).all())
        for j, h in enumerate(x["hold"]):
            e = example(x, y, ptr, j)
            item, c = inputs(x, y, ptr, j, e)
            groups[int(h)].append(item)
            stats[int(h)].update(c)
    rows = []
    for group, record, old in zip(groups, stats, table("almond_schedule"), strict=True):
        check(len(group) == record["n"] == int(old["n"]))
        check(
            all(
                int(old[k]) == record[k]
                for k in ("crops", "swapped", "pieces", "positive", "shared", "positions")
            )
        )
        check(
            record["complete"]
            == record["supported"] + sum(record[k] for k in ("overlap", "excess", "length"))
        )
        report = (
            "n",
            "crops",
            "swapped",
            "pieces",
            "positive",
            "shared",
            "positions",
            "single",
            "multiple",
            "complete",
            "excess",
            "overlap",
            "length",
            "supported",
            "lists",
            "copies",
            "list_crops",
            "components",
        )
        rows.append(dict(group=old["group"], **{k: record[k] for k in report}))
    return *groups, rows


def batch(data, ix, minimum=0):
    width = (max(minimum, max(data[i].size for i in ix)) + 7) // 8 * 8
    shape = (len(ix), WIDTH, width)
    ids = np.zeros(shape, "i")
    valid = np.zeros(shape, bool)
    side = np.zeros(shape, "i")
    mask = np.zeros((*shape, 2), bool)
    gold = np.zeros((*shape, 4), bool)
    count = np.zeros(shape[:2], "i")
    for j, i in enumerate(ix):
        s = data[i]
        for dest, part in zip(
            (ids, valid, side, mask, gold), (s.ids, s.valid, s.side, s.mask, s.target), strict=True
        ):
            dest[j, :, : s.size] = part
        count[j] = s.k
    check(
        valid[:, :, 0].all()
        and (mask[:, :, :, 0].any(2)).any(1).all()
        and not (mask & ~valid[:, :, :, None]).any()
    )
    return (ids.reshape(-1, width), side.reshape(-1, width), valid.reshape(-1, width)), (
        mask,
        gold,
        count,
    )
