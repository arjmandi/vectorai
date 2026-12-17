"""Score immutable requests, reconstructed quotations and fixed article groups."""

from collections import defaultdict

import numpy as np

from .pine import FRACTIONS, MAIN, SELECTORS
from .rowan import check

NAMES = ("original", "adapted")
RATES = ("source", "f1", "em", "given", "grounded", "matches", "lost", "changes")


def choose(answers, addresses):
    """Compare the two observed strengths. Ties follow document number, never label order."""
    a = np.asarray(answers, float)
    check(
        a.ndim == 2
        and a.shape == (len(addresses), 6)
        and len(a) % 2 == 0
        and np.isfinite(a).all()
        and (addresses[::2] != addresses[1::2]).all()
    )
    value = a[:, 3] - 0.5 * a[:, 4]
    pick = (value[1::2] > value[::2]) | (
        (value[1::2] == value[::2]) & (addresses[1::2] < addresses[::2])
    )
    return 2 * np.arange(len(pick)) + pick.astype(int)


def indicators(answer, teacher, possible, addresses, score):
    check(
        score.shape == (len(answer), 2)
        and np.isfinite(score).all()
        and ((0 <= score) & (score <= 1)).all()
        and possible.dtype == bool
        and possible.shape == (len(answer),)
        and teacher.shape == answer.shape
    )
    k = choose(answer, addresses)
    right = k % 2 == 0
    same = (answer[:, 1:3] == teacher[:, 1:3]).all(1)
    check(not (same & ~possible).any())

    def both(x):
        return x.reshape(-1, 2).mean(1)

    return dict(
        source=right.astype(float),
        f1=score[k, 1],
        em=score[k, 0],
        given=score[::2, 1],
        grounded=score[k, 1] * right,
        matches=both(same),
        lost=both(~possible),
        changes=both(~same & possible),
        source_match=same[::2],
        rival_match=same[1::2],
        source_missing=~possible[::2],
        rival_missing=~possible[1::2],
    )


def contrast(samples, title, draws=10_000):
    rng = np.random.default_rng(3493234)
    unique, group = np.unique(title, return_inverse=True)
    n = len(unique)
    w = rng.multinomial(n, [1 / n] * n, size=draws).astype(float)
    counts = np.bincount(group)
    denom = w @ counts
    for rate in FRACTIONS:
        for reader in NAMES:
            comparison = [("original", "full", 1.0)] + [
                (reader, k, rate) for k in SELECTORS if k != MAIN
            ]
            if reader == "adapted":
                comparison.append(("original", MAIN, rate))
            base = samples[reader, MAIN, rate]
            for other, control, other_rate in comparison:
                ref = samples[other, control, other_rate]
                for metric in RATES:
                    x = 100 * (base[metric].astype(float) - ref[metric].astype(float))
                    delta = np.bincount(group, weights=x)
                    lo, hi = np.quantile(w @ delta / denom, [0.025, 0.975])
                    primary = int(
                        reader == "adapted"
                        and rate == 0.25
                        and (
                            (control == "full" and metric in ("source", "f1"))
                            or (control in ("matched", "window") and metric == "f1")
                        )
                    )
                    yield dict(
                        primary=primary,
                        reader=reader,
                        rate=rate,
                        model=MAIN,
                        control=control,
                        other=other,
                        metric=metric,
                        n=len(x),
                        groups=n,
                        change=x.mean(),
                        low=lo,
                        high=hi,
                        up=int((x > 0).sum()),
                        down=int((x < 0).sum()),
                    )


def groups(samples, title):
    for (reader, method, rate), out in samples.items():
        bytitle = defaultdict(list)
        for i, k in enumerate(title):
            bytitle[int(k)].append(i)
        for k, ix in sorted(bytitle.items()):
            yield dict(
                reader=reader,
                method=method,
                rate=rate,
                article=k,
                n=len(ix),
                **{field: float(v[ix].sum()) for field, v in out.items()},
            )
