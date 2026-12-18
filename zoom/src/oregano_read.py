"""Recover four roles at original word boundaries. Preserve untouched binary16 logits."""

import numpy as np

from .almond_read import batches, key
from .caraway_reader import MISSING
from .cumin_read import new_values
from .guten import check
from .oregano import ARMS, HOME, SIZE
from .tulip import digest


def path(row, mode):
    check(mode in ARMS)
    return HOME / ("oregano-%s-%s-%04d.npz" % (mode, *key(row)))


def reopen(row, mode):
    f = path(row, mode)
    check(int(row["bytes"]) == f.stat().st_size and digest(f) == row["sha"])
    with np.load(f) as z:
        return dict(z)


def restored(base, data):
    check(set(data) == {"score", "null"})
    for k, shape in (("score", (len(base["sizes"]), 4)), ("null", (len(base["data"]), SIZE))):
        x = data[k]
        check(x.dtype == np.float16 and x.shape == shape and np.isfinite(x).all())
    check((data["score"][base["sizes"] == 0] == MISSING).all())
    check((data["null"][base["data"][:, 2] == 0] == 0).all())
    return {**base, **{k: v.astype("f") for k, v in data.items()}}


def outer(base, updated):
    return new_values(base, {k: updated[k][:, :2] for k in ("null", "score")})


def collect(net, base, samples):
    n = len(base["data"])
    seen = np.zeros(n, bool)
    values = dict(
        null=np.zeros((n, SIZE), "f"),
        score=np.full((len(base["sizes"]), 4), MISSING, "f"),
    )
    for group, x in batches(samples):
        pred = net.predict(*x)
        check(pred.shape == (*x[0].shape, SIZE) and np.isfinite(pred).all())
        for s, row in zip(group, pred, strict=True):
            i = s.slot
            check(not seen[i] and len(row) == base["data"][i, 5])
            seen[i] = True
            a, b = base["ptr"][i : i + 2]
            check(np.array_equal(base["sizes"][a:b], s.sizes))
            values["null"][i] = row[0]
            values["score"][a:b, :2] = s.gather(row[:, :2])
            values["score"][a:b, 2:] = s.gather(row[:, 2:4])
    check(np.array_equal(seen, base["data"][:, 2] > 0))
    data = {k: v.astype("<f2") for k, v in values.items()}
    y = restored(base, data)
    check(all(np.array_equal(v, y[k]) for k, v in values.items()))
    return data
