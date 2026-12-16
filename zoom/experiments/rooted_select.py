"""Choose temperatures using only the likelihood of development annotations."""

from collections import defaultdict

import numpy as np

from src.fragment_rank import marks
from src.rooted_features import PAIRS, TYPES, patterns
from src.rooted_law import BLEND, TEMPS, likelihood, mix, prefixes

from .common import write
from .rooted_data import checks, files, load, read, tab

FAMILIES = ("mask", "start", *TYPES)


def reopen(split):
    if split not in ("val", "test"):
        raise ValueError("Check population")
    checks("PLAN", "TRAIN", "EXAMPLES", "FITS", "READER", "VAL" if split == "val" else "TEST")
    for (b, item), row in zip(files(split).items(), tab("rooted_" + split + "_read"), strict=True):
        if b != int(row["book"]) or row["source"] != item[0] or row["prior"] != item[2]:
            raise ValueError("Different fitting and reading inputs")
        yield load(b, item), read(f"read-{b}", row["sha256"])


def observed(x, d, keep, hit, h):
    s = x.scores[keep]
    k = hit.sum(1)
    g = patterns(hit[:, :3])
    tail = hit[:, 3:]
    pair = np.array([PAIRS.index((int(a), int(b))) for a, b in zip(h, k, strict=True)])
    known = d["conditioned"][keep, g]
    direct = {"local": d["local"][keep], "pairs": d["pairs"][keep], "conditioned": known}
    pi = d["pi"][keep, pair]
    return s, k, g, tail, direct, -np.log(pi)


def menu():
    for kind in FAMILIES:
        for beta in BLEND if kind in TYPES else (0.0,):
            for temp in TEMPS:
                yield kind, beta, temp


def losses(raw, choices):
    s, k, g, tail, direct, _ = raw
    for kind, beta, temp in choices:
        if kind == "mask":
            result = -np.log(prefixes(s, temp)[np.arange(len(s)), g, k])
        else:
            blend = s[:, 3:] if kind == "start" else mix(s, direct[kind], beta)
            result = likelihood(blend, tail, temp)
        if not np.isfinite(result).all() or np.min(result) < -1e-10:
            raise ArithmeticError("Invalid set probability")
        yield (kind, beta, temp), result


def choose(grid):
    keys = {(v["family"], v["beta"], v["temperature"]) for v in grid}
    if (
        keys != set(menu())
        or len(keys) != len(grid)
        or not np.isfinite([v["loss"] for v in grid]).all()
    ):
        raise ValueError("Expected complete likelihood grid")
    return [
        min(
            (v for v in grid if v["family"] == kind),
            key=lambda v: (v["loss"], v["beta"], v["temperature"]),
        )
        for kind in FAMILIES
    ]


def params():
    checks("SELECT", "SELECTION")
    items = tab("rooted_selected")
    result = {r["family"]: (float(r["beta"]), float(r["temperature"])) for r in items}
    if (
        tuple(result) != FAMILIES
        or len(items) != len(result)
        or not set((k, *v) for k, v in result.items()).issubset(set(menu()))
    ):
        raise ValueError("Check calibration choices")
    return result


def main():
    from .volume_data import gold

    checks("SELECT")
    rows = defaultdict(list)
    n = 0
    for x, d in reopen("val"):
        keep, hit, h = marks(gold(x.book), x.ids)
        n += len(keep)
        raw = observed(x, d, keep, hit, h)
        for key, value in losses(raw, menu()):
            rows[key].append(value.mean())
    grid = [
        dict(family=a, beta=b, temperature=c, works=len(loss), n=n, loss=np.mean(loss))
        for (a, b, c), loss in rows.items()
    ]
    pick = choose(grid)
    write("rooted_val_likelihood", grid)
    write("rooted_selected", pick)
    for row in pick:
        print(row, flush=True)


if __name__ == "__main__":
    main()
