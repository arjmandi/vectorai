"""Additional per-row costs, literal address scoring and paired evidence."""

import numpy as np

from .guten import check
from .linden import CHANNELS, MODES, NARROW, RATE, SCALES
from .pine_score import choose
from .poplar import fees

READERS = (*MODES, "previous")
PLANS = tuple(("heat", f, "both") for f in SCALES)
DRAWS = 10000
SEED = 912243
AUX = (CHANNELS * 3 + 2 + 384 + 384) * NARROW


def charges(pack, path):
    z = fees(pack, path, "both", "heat")
    active = (path.first.sum(1) + path.final.sum(1)).astype(int)
    padded = np.full(len(active), path.first.shape[1] + path.final.shape[1])
    check(
        np.array_equal(6 * active, z["layers"]) and np.array_equal(6 * padded, z["padded_layers"])
    )
    return dict(
        **z,
        msg=active * AUX,
        padded_msg=padded * AUX,
        stored=(active - 2 * (pack.question + 3)) * CHANNELS,
        source_visits=pack.length * 2,
        inactive=pack.length * 2 - active + 2 * (pack.question + 3),
    )


def match_offsets(data, answer, bounds):
    selected = choose(answer, data.addr)
    slot = data.passage
    offset = slot.ptr[data.addr[selected]]
    left, right = answer[selected, 1:3].astype(int).T
    pred = np.stack((slot.slots[offset + left, 0], slot.slots[offset + right - 1, 1]), axis=1)
    target = bounds[data.ask[selected]]
    check(pred.shape == (len(selected), 2) and target.shape[2] == 2)
    hit = (pred[:, None] == target).all(2).any(1) & (selected % 2 == 0)
    return hit, pred


def names(key):
    return "_".join(str(v) for v in key)


def comparisons(profiles, f):
    me = ("linden", "flux", "heat", f, "both")
    single = ("linden", "none", "heat", f, "both")
    others = [k for k in profiles if k != me and k[3] == f]
    check(me in profiles and single in others)
    return me, dict(
        no_message=[single],
        same_fit=[k for k in others if k[0] == "linden" and k[1] in ("average", "nearest", "self")],
        equal=others,
        up_to=[k for k in profiles if k != me and k[3] <= f],
        previous=[("linden", "previous", "heat", f, "both")],
        original=[("poplar", "original", "full", 1.0, "omit")],
        adapted=[("poplar", "adapted", "full", 1.0, "omit")],
    )


def paired(stage, counts, profiles):
    check(len(counts) == 48 and counts.sum() == 1024)
    seed = SEED
    rng = np.random.default_rng(seed)
    shares = np.vstack((np.ones(48, int), rng.multinomial(48, np.full(48, 1 / 48), size=DRAWS)))
    n = shares @ counts
    records = []
    for f in SCALES:
        me, pools = comparisons(profiles, f)
        options = {k for w in pools.values() for k in w}
        labels = [me, *sorted(options)]
        z = np.stack([profiles[key][:, :5] for key in labels], axis=1)
        check(z.shape == (48, len(labels), 5))
        all_ = (
            (shares @ z.reshape(48, -1)).reshape(len(shares), len(labels), 5)
            * 100
            / n[:, None, None]
        )
        check((all_ >= 0).all() and (all_ <= 100 + 1e-10).all())
        for key, pool in pools.items():
            ix = np.array([labels.index(k) for k in pool])
            check(len(ix) > 0)
            best = all_[:, ix].max(1)
            leader = ix[np.argmax(all_[0, ix], axis=0)]
            gap = all_[:, 0] - best
            metrics = ["source", "f1", "em", "given", "grounded", "both"]
            for j, name in enumerate(metrics):
                worst = name == "both"
                v = gap[:, :2].min(1) if worst else gap[:, j]
                q = int(gap[0, :2].argmin()) if worst else j
                low, high = np.quantile(v[1:], [0.025, 0.975])
                records.append(
                    dict(
                        stage=stage,
                        fraction=f,
                        primary=int(f == RATE),
                        against=key,
                        controls=len(pool),
                        metric=name,
                        leader=names(labels[leader[q]]),
                        displayed=metrics[q],
                        mine=all_[0, 0, q],
                        rival=best[0, q],
                        delta=v[0],
                        low=low,
                        high=high,
                        strict=int(v[0] >= -1e-10),
                        tolerance=int(v[0] >= -1 - 1e-10),
                        lower_strict=int(low >= 0),
                        lower_tolerance=int(low >= -1),
                        seed=seed,
                        draws=DRAWS,
                    )
                )
    return records
