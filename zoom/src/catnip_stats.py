"""Passage-matched resampling with the best price-matched alternative in every draw."""

import numpy as np

from .bluebell import LEVELS
from .catnip_display import NAMES
from .catnip_grade import FIELDS, LABELS, cohorts
from .guten import check
from .lilac_grade import DRAWS, SEED


def intervals(counts, selection, draws=DRAWS):
    choices, pools = cohorts(selection)
    n = len(counts)
    targets = [choices["primary"], choices["direct"]]
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), draws + 1).astype("f")
    weights[0] = 1
    divisor = weights @ counts[:, 0, 0, 0].astype("f")
    check(np.all(divisor > 0))
    out = []
    for field in FIELDS:
        data = counts[:, :, :, LABELS.index(field)].reshape(n, -1).astype("f")
        stats = (weights @ data).reshape(len(weights), len(NAMES), 4)
        check(np.array_equal(stats[0], counts[:, :, :, LABELS.index(field)].sum(0)))
        for tag, mask in pools.items():
            idx = np.flatnonzero(mask)
            best = np.max(stats[:, idx, :], axis=1)
            rival = idx[np.argmax(stats[0, idx], axis=0)]
            for j in targets:
                if mask[j]:
                    continue
                tally = stats[:, j]
                delta = (tally - best).astype("d") * 100 / divisor[:, None]
                check(not np.any(delta[:, -1]))

                def summary(place, a, b, c, y, j=j, field=field, tag=tag, idx=idx):
                    l1, l2, h2, h1 = np.quantile(y[1:], [0.0125, 0.025, 0.975, 0.9875])
                    out.append(
                        dict(
                            outcome=field,
                            policy=NAMES[j],
                            pool=tag,
                            entries=len(idx),
                            width=place,
                            rival=c,
                            n=int(divisor[0]),
                            pick=a,
                            other=b,
                            gap=y[0],
                            lower=l2,
                            upper=h2,
                            two_low=l1,
                            two_high=h1,
                            draws=draws,
                        )
                    )

                for w, name in enumerate(LEVELS):
                    summary(name, int(tally[0, w]), int(best[0, w]), NAMES[rival[w]], delta[:, w])
                summary(
                    "mean",
                    float(tally[0, 1:].mean()),
                    float(best[0, 1:].mean()),
                    "per_width",
                    delta[:, 1:].mean(1),
                )
                worst = 1 + int(np.argmin(delta[0, 1:3]))
                summary(
                    "min_first_two",
                    int(tally[0, worst]),
                    int(best[0, worst]),
                    NAMES[rival[worst]],
                    delta[:, 1:3].min(1),
                )
    return out
