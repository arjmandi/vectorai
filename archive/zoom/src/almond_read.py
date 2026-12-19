"""Replay locked crops by source address. No answer data is needed to read a page."""

import numpy as np

from .almond import HOME
from .almond_fit import ARMS
from .caraway import TEST, TRAIN, records
from .caraway_rank import LIMIT
from .caraway_reader import BOUNDARY, GROUP, MISSING, SIZE, Sample, captured
from .chervil import stream
from .cumin_read import enroll, new_values, verify_samples
from .cumin_train import read_rows
from .guten import check
from .sumac_data import table
from .tulip import digest

MODES = ("origin", *ARMS)


def stem(mode):
    check(mode in MODES)
    return "almond_" + mode


def key(row):
    return row["shard"], int(row["block"])


def path(row, mode):
    check(mode == "pieces" or mode in MODES)
    return HOME / ("%s-%s-%04d.npz" % (mode, *key(row)))


def reopen(row, mode):
    f = path(row, mode)
    check(int(row["bytes"]) == f.stat().st_size and digest(f) == row["sha"])
    with np.load(f) as z:
        return dict(z)


def pack(base, samples):
    n = base["data"][:, 2].astype("i")
    check(len(n) % LIMIT == 0 and n.max() <= SIZE)
    ptr = np.cumsum(np.r_[0, n], dtype="i")
    ids = np.full(ptr[-1], -1, "i")
    for v in samples:
        a, b = ptr[v.slot : v.slot + 2]
        check(len(v.ids) == b - a and (ids[a:b] == -1).all())
        ids[a:b] = v.ids
    check((ids >= 0).all() and (ids < 30522).all())
    return dict(pieces=ids.astype("<u2"))


def replay(base, saved, h):
    check(set(saved) == {"pieces"})
    ids = saved["pieces"]
    data = base["data"]
    ptr = np.cumsum(np.r_[0, data[:, 2]], dtype="i")
    check(ids.shape == (ptr[-1],) and ids.dtype == np.uint16 and (ids < 30522).all())
    out = []
    for i in np.flatnonzero(data[:, 2]):
        u, v, n, t, q, _ = data[i]
        a, b = base["ptr"][i : i + 2]
        x = ids[ptr[i] : ptr[i + 1]].tolist()
        check(n <= SIZE and t >= 2 and n > t + 1 and (x[0], x[t - 1], x[-1]) == (101, 102, 102))
        out.append(Sample(i, u, v, x, t, base["sizes"][a:b], q))
    check(verify_samples(base, out) == h)
    return sorted(out, key=lambda v: len(v.ids))


def batches(samples):
    for start in range(0, len(samples), GROUP):
        group = samples[start : start + GROUP]
        widths = np.array([len(v.ids) for v in group], "i")
        check(widths.min() >= 4 and widths.max() <= SIZE)
        place = np.arange(widths.max())[None, :]
        visible = place < widths[:, None]
        types = visible & (place >= np.array([v.prefix for v in group])[:, None])
        ids = np.zeros(visible.shape, "i")
        ids[visible] = np.concatenate([v.ids for v in group])
        yield group, (ids, types.astype("i"), visible)


def collect(net, base, samples):
    check(len(samples) == np.count_nonzero(base["data"][:, 2]))
    values = {"null": np.zeros_like(base["null"]), "score": np.full_like(base["score"], MISSING)}
    check(values["score"].dtype == np.float32)
    for group, x in batches(samples):
        pred = net.predict(*x)
        check(pred.shape == (*x[0].shape, 2) and np.isfinite(pred).all())
        for s, row in zip(group, pred, strict=True):
            check(len(row) == base["data"][s.slot, 5])
            a, b = base["ptr"][s.slot : s.slot + 2]
            values["null"][s.slot] = row[0]
            values["score"][a:b] = s.gather(row)
    data = {k: v.astype("<f2") for k, v in values.items()}
    y = restored(base, data)
    check(all(np.array_equal(v, y[k]) for k, v in values.items()))
    return data


def restored(old, data):
    check(all(v.dtype == np.float16 for v in data.values()))
    return new_values(old, {k: v.astype("f") for k, v in data.items()})


def differences(a, b):
    n = diff = 0
    high = 0.0
    total = 0.0
    for k, i in (("null", a["data"][:, 2] > 0), ("score", a["sizes"] > 0)):
        d = np.abs(a[k][i] - b[k][i])
        total += d.sum(dtype="d")
        n += d.size
        high = max(high, float(d.max(initial=0.0)))
    for u, v in zip(a["ptr"][:-1], a["ptr"][1:], strict=True):
        if v > u:
            diff += int(np.any(a["score"][u:v].argmax(0) != b["score"][u:v].argmax(0)))
    return dict(endpoints=n, delta=total, peak=high, changed=diff)


def blocks(which):
    check(which in (TRAIN, TEST))
    for a, b in zip(records("read_" + which), read_rows("read_" + which), strict=True):
        check(all(a[t] == b[t] for t in a if t not in ("sha", "bytes")))
        yield a, b


def checked(which, mode):
    for (a, b), c in zip(blocks(which), table(stem(mode) + "_read_" + which), strict=True):
        check(key(a) == key(c) and b["inputs"] == c["inputs"])
        yield a, c


def adapted(which, mode):
    check(which in ("fit", "val", "eval"))
    split = TEST if which == "eval" else TRAIN
    index = {key(a): (a, c) for a, c in checked(split, mode)}
    current = None
    for p in stream(which):
        k = p.shard, p.j // BOUNDARY
        if k != current:
            a, c = index[k]
            x = restored(captured(a), reopen(c, mode))
            current = k
        yield enroll(p, x)
