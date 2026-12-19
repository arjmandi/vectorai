"""Independent brute force on every first-appearance assignment of the physical words."""

from functools import lru_cache
from itertools import product

import numpy as np

from src.azalea_path import couple, grid
from src.guten import check
from src.velocity_store import check_seals

from .common import write


@lru_cache(maxsize=10)
def all_masks(n):
    at = np.array(list(product(range(4), repeat=n)), dtype="i1")
    return at[:, None, :] <= np.arange(3)[None, :, None]


def score(n, caps, span, weights):
    rows = all_masks(n)
    legal = (rows.sum(2) <= caps).all(1)
    xs = rows[legal]
    v = np.zeros(len(xs), "i8")
    for (a, b), w in zip(span, weights, strict=True):
        v += w * xs[:, :, a:b].all(2).sum(1)
    return int(v.max()), len(xs), len(rows)


def main():
    check_seals("AZALEA-PATH", "AZALEA-PATH-CODE", "BIND-CORE")
    rng = np.random.default_rng(814047)
    rows = []
    for i in range(2048):
        n = 2 + i % 5
        caps = np.sort(rng.choice(n + 1, 3, replace=False))
        m = int(rng.integers(1, 21))
        spans = np.array([np.sort(rng.choice(n + 1, 2, replace=False)) for _ in range(m)])
        weights = rng.integers(1, 31, m)
        layout = grid(n, spans, weights)
        opt, legal, total = score(n, caps, spans, weights)
        fast = couple(layout, caps, 100000)
        alt = couple(layout, caps, 100000, direct=True)
        seed = max(fast.choices[k].value for k in ("middle", "forward", "backward"))
        check(fast.lower == fast.upper == alt.lower == alt.upper == opt)
        check(seed <= opt <= fast.choices["independent"].value)
        rows.append(
            dict(
                case=i,
                n=n,
                phrases=m,
                small=caps[0],
                medium=caps[1],
                large=caps[2],
                paths=total,
                feasible=legal,
                **{k: p.value for k, p in fast.choices.items()},
                seed=seed,
                brute=opt,
                scan=alt.upper,
                expanded=fast.expanded,
                calls=fast.calls,
            )
        )
    write("azalea_exact", rows)
    print(
        "verified",
        len(rows),
        sum(r["paths"] for r in rows),
        sum(r["seed"] < r["coupled"] for r in rows),
    )


if __name__ == "__main__":
    main()
