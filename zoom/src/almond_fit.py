"""Fixed exposures. Only the fitting sampler can prioritize a marked crop."""

from dataclasses import dataclass

import numpy as np

from .almond import HOME
from .almond_inputs import paths, reopen
from .guten import check
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

ARMS = ("local", "shared", "address")
WIDTH = 4
BATCH = 6
SEED = 910975
EPOCHS = 2
BLOCK = BATCH * 64
PARAMETERS = 17745410


def model_path(mode, pilot=False):
    check(mode in ARMS)
    return HOME / (mode + ("-pilot" if pilot else "") + ".safetensors")


def indices(a, b, flag, train):
    chosen = np.arange(a, min(a + WIDTH, b))
    if train and b > a + WIDTH:
        for i in (2, 1):
            any_gold = np.flatnonzero(flag[a:b, i])
            if len(any_gold):
                if any_gold[0] >= WIDTH:
                    chosen[-1] = a + any_gold[0]
                break
    return chosen


@dataclass
class Example:
    ids: np.ndarray
    side: np.ndarray
    valid: np.ndarray
    local: np.ndarray
    pool: np.ndarray
    count: np.ndarray
    address: np.ndarray
    n: int
    swapped: int
    shared: int
    single: int

    @property
    def size(self):
        return self.ids.shape[1]


def example(x, y, ptr, j):
    a, b = x["ptr"][j : j + 2]
    selected = indices(a, b, y["flag"], not x["hold"][j])
    if not len(selected):
        return None
    length = np.diff(x["parts"][a : b + 1])[selected - a]
    size = int(length.max())
    ids = np.zeros((WIDTH, size), "u2")
    side = np.zeros_like(ids, dtype=bool)
    valid = np.zeros_like(ids, dtype=bool)
    where = np.full((WIDTH, size, 2), -1, "i")
    gold = np.zeros_like(where, bool)
    for k, i in enumerate(selected):
        n = length[k]
        _, start, end, p = x["crop"][i]
        tokens = x["tokens"][x["parts"][i] : x["parts"][i + 1]]
        pieces = x["length"][x["words"][i] : x["words"][i + 1]]
        idx = pieces > 0
        bounds = p + np.cumsum(np.r_[0, pieces], dtype="i")
        ids[k, :n] = tokens
        valid[k, :n] = True
        side[k, p:n] = True
        address = np.arange(start, end, dtype="i")[idx]
        where[k, bounds[:-1][idx], 0] = address
        where[k, bounds[1:][idx] - 1, 1] = address
        for _, _, u, v in y["span"][ptr[i] : ptr[i + 1]]:
            gold[k, u, 0] = gold[k, v, 1] = True
    # Extra slots receive a finite attention problem and zero loss weight.
    valid[len(selected) :, 0] = True
    ids[len(selected) :, 0] = 101
    check((where[gold] >= 0).all() and (where[:, 0] < 0).all())
    physical = where[..., 0]
    loc, ix, m = np.unique(physical[physical >= 0], return_inverse=True, return_counts=True)
    count = np.zeros_like(where, "u1")
    pooled = np.zeros_like(where, bool)
    for h in range(2):
        col = where[..., h]
        check(np.array_equal(col[col >= 0], loc[ix]))
        count[..., h][col >= 0] = m[ix]
        pooled[..., h] = np.isin(col, col[gold[..., h]])
    check((~gold | pooled).all() and np.array_equal(count > 0, where >= 0))
    return Example(
        ids,
        side,
        valid,
        gold,
        pooled,
        count,
        where,
        len(selected),
        int(selected[-1] >= a + WIDTH),
        int(x["shared"][j]),
        int(y["tag"][j, 2] == 1),
    )


def dataset():
    check_seals("ALMOND-INPUTS", "ALMOND-INPUT-CODE", "ALMOND-FIT-PLAN")
    train, dev = [], []
    empty = [0, 0]
    for row in table("almond_panel"):
        k = row["shard"]
        check(digest(paths(k)[2]) == row["receipt"])
        x, y, d = reopen(k)
        check(all(str(v) == row[t] for t, v in d["panel"].items()))
        ptr = y["span"][:, 0].searchsorted(np.arange(len(y["flag"]) + 1))
        check((np.diff(ptr) == y["flag"][:, 1]).all())
        for j, h in enumerate(x["hold"]):
            e = example(x, y, ptr, j)
            if e is None:
                empty[int(h)] += 1
            else:
                (dev if h else train).append(e)
    check(
        empty == [0, 0]
        and len(train) == 10946
        and len(dev) == 1448
        and not any(e.swapped for e in dev)
    )
    return train, dev


def schedule(data, epoch=None):
    sizes = np.array([e.size for e in data])
    if epoch is None:
        order = np.argsort(sizes, kind="stable")
    else:
        rng = np.random.default_rng(SEED + epoch)
        order = rng.permutation(len(data))
        for k in range(0, len(order), BLOCK):
            v = order[k : k + BLOCK]
            v[:] = v[np.argsort(sizes[v], kind="stable")]
        blocks = order[: len(order) // BATCH * BATCH].reshape(-1, BATCH)
        rng.shuffle(blocks)
    check(np.array_equal(np.sort(order), np.arange(len(data))))
    return [order[k : k + BATCH] for k in range(0, len(data), BATCH)]


def batch(data, ix, minimum=0):
    b = len(ix)
    width = (max(minimum, max(data[i].size for i in ix)) + 7) // 8 * 8
    shape = (b, WIDTH, width)
    ids = np.zeros(shape, "i")
    valid = np.zeros(shape, bool)
    side = np.zeros(shape, "i")
    local, pooled = [np.zeros((*shape, 2), bool) for _ in range(2)]
    count = np.zeros((*shape, 2), "f")
    for j, i in enumerate(ix):
        e = data[i]
        for x, y in zip(
            (ids, valid, side, local, pooled, count),
            (e.ids, e.valid, e.side, e.local, e.pool, e.count),
            strict=True,
        ):
            x[j, :, : e.size] = y
    active = count[:, :, :, 0].any(2)
    check(active.any(1).all() and valid[:, :, 0].all())
    return (ids.reshape(-1, width), side.reshape(-1, width), valid.reshape(-1, width)), (
        local,
        pooled,
        count,
    )


def diagnostics(data, name):
    n = len(data)
    valid = sum(int(e.valid.sum()) - (WIDTH - e.n) for e in data)
    num = sum(e.n for e in data)
    positive = sum(int(e.local.any()) for e in data)
    copies = sum(int((e.count[..., 0] > 0).sum()) for e in data)
    unique = sum(int(np.unique(e.address[..., 0][e.address[..., 0] >= 0]).size) for e in data)
    return dict(
        group=name,
        n=n,
        crops=num,
        swapped=sum(e.swapped for e in data),
        pieces=valid,
        positive=positive,
        shared=sum(e.shared for e in data),
        positions=copies,
        distinct=unique,
        repeated=sum(int(e.count.max() > 1) for e in data),
        repeated_positive=sum(int((e.pool & (e.count > 1)).any()) for e in data),
        split=sum(int((e.pool != e.local).any()) for e in data),
    )


def rate(step, n):
    warm = max(1, int(0.08 * n))
    return 1.5e-5 * min((step + 1) / warm, (n - step) / max(1, n - warm + 1), 1)
