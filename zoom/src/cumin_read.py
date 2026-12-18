"""Second reader. Preserve the source intervals of every observation, including negative pages."""

import hashlib
from dataclasses import replace

import numpy as np

from .caraway import TEST, TRAIN, records
from .caraway_rank import LIMIT
from .caraway_reader import BOUNDARY, GROUP, MISSING, captured
from .chervil import stream
from .cumin import HOME
from .cumin_train import read_rows
from .guten import check
from .tulip import digest


def path(shard, block):
    return HOME / (shard + "-read-%04d.npz" % block)


def verify_samples(base, samples):
    data = base["data"]
    limits = base["ptr"]
    valid = set(np.flatnonzero(data[:, 2]))
    inputs = hashlib.sha256()
    ordered = sorted(samples, key=lambda v: len(v.ids))
    for j in range(0, len(samples), GROUP):
        batch = ordered[j : j + GROUP]
        width = len(batch[-1].ids)
        for v in batch:
            s = v.slot
            check(s in valid)
            valid.remove(s)
            a, b = limits[s : s + 2]
            received = (v.begin, v.end, len(v.ids), v.prefix, v.query, width)
            check(tuple(data[s]) == received and np.array_equal(base["sizes"][a:b], v.sizes))
            check(len(v.ids) == v.prefix + v.sizes.sum() + 1)
            inputs.update(np.asarray((s, *received, *v.ids), "<i4").tobytes())
    check(not valid)
    return inputs.hexdigest()


def new_values(old, values):
    check(set(values) == {"score", "null"})
    for key in values:
        v = values[key]
        check(v.dtype == np.float32 and v.shape == old[key].shape and np.isfinite(v).all())
    check((values["score"][old["sizes"] == 0] == MISSING).all())
    check((values["null"][old["data"][:, 2] == 0] == 0).all())
    return {**old, **values}


def read(row, base):
    f = path(row["shard"], int(row["block"]))
    check(digest(f) == row["sha"])
    with np.load(f) as z:
        return new_values(base, dict(z))


def check_lengths(prior, current):
    for k in ("data", "sizes", "ptr"):
        check(np.array_equal(prior[k], current[k]))
    return {k: current[k] for k in ("score", "null")}


def enroll(page, x):
    i = page.j % BOUNDARY * LIMIT
    j = i + len(page.chosen)
    a, b = x["ptr"][[i, j]]
    record = dict(
        data=x["data"][i:j],
        ptr=x["ptr"][i : j + 1] - a,
        null=x["null"][i:j],
        sizes=x["sizes"][a:b],
        score=x["score"][a:b],
    )
    check_lengths(page.info, record)
    return replace(page, info=record)


def adapted(which):
    split = TEST if which == "eval" else TRAIN
    lookup = {}
    for original, new in zip(records("read_" + split), read_rows("read_" + split), strict=True):
        check(
            all(
                new[k] == original[k]
                for k in ("shard", "block", "offset", "reads", "pages", "words", "used", "padded")
            )
        )
        lookup[original["shard"], int(original["block"])] = (original, new)
    current = None
    for p in stream(which):
        key = p.shard, p.j // BOUNDARY
        if key != current:
            old, r = lookup[key]
            x = read(r, captured(old))
            current = key
        yield enroll(p, x)
