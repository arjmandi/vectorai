"""Grade two recorded service repetitions without reselection of the deployed policy."""

import numpy as np

from .cashew_grade import METRICS
from .guten import check
from .macadamia_time import ALL_EIGHT, MAIN, PROGRAMS
from .macadamia_time_audit import COSTS
from .mango_stats import DRAWS, SEED

P = len(PROGRAMS)
EIGHT = PROGRAMS.index(ALL_EIGHT)
FOCUS = PROGRAMS.index(MAIN)
NAMES = tuple(t.key for t in PROGRAMS)
FIXED = np.array(
    [
        t.family == "fixed" or t.family == "legacy" and t.name in ("one", "eight", "mixture")
        for t in PROGRAMS
    ]
)
REFERENCE = ("live", "archive", "both")
TOLERANCE = (0.0, 0.01)
REPEATS = ("first", "second", "mean")


def summarize(raw, cluster, late, hard):
    n = len(cluster)
    check(raw.shape == (P, 2, n, len(METRICS)) and ((raw >= 0) & (raw <= 1)).all())
    check(late.shape == hard.shape == (n,) and late.dtype == hard.dtype == bool)
    check(
        np.array_equal(raw[:, :, :, 2], raw[:, :, :, 0] * late)
        and np.array_equal(raw[:, :, :, 3], raw[:, :, :, 0] * hard)
    )
    check(np.array_equal(raw[:, :, :, 5], raw[:, :, :, 0] * raw[:, :, :, 1]))
    check(np.array_equal(np.unique(cluster), np.arange(48)))
    size = np.column_stack([np.ones((n, 2), "i"), late, hard])
    count = np.zeros((48, 4), "i")
    np.add.at(count, cluster, size)
    scores = np.zeros((48, P, 2, len(METRICS)))
    np.add.at(scores, cluster, raw.transpose(2, 0, 1, 3))
    return count, scores


def samples(count, scores, archive):
    check(scores.shape == (48, P, 2, len(METRICS)) and count.shape == (48, 4))
    weights = np.random.default_rng(SEED).multinomial(48, np.full(48, 1 / 48), DRAWS + 1)
    weights[0] = 1
    n = weights @ count
    check(np.array_equal(n, archive["count"]) and np.array_equal((n > 0).all(1), archive["valid"]))
    check(n[0].tolist() == [2048, 2048, 77, 27])
    denom = n[:, [0, 1, 2, 3, 0, 0]]
    value = (weights @ scores.reshape(48, -1)).reshape(DRAWS + 1, P, 2, len(METRICS))
    return value / np.where(denom > 0, denom, np.nan)[:, None, None, :]


def eligible(y, ref, tol):
    check(y.shape[-2:] == (2, len(METRICS)) and ref.shape[-2:] == (2, 4))
    return (y[..., :4] >= ref[..., None, :, :] - tol - 1.0e-12).all(-1)


def rivals():
    return {"all": np.arange(P) != FOCUS, "fixed": FIXED.copy()}


def fastest(cost, ok, mask):
    check(
        cost.shape == ok.shape == mask.shape == (P,)
        and (cost > 0).all()
        and np.isfinite(cost).all()
    )
    v = np.flatnonzero(ok & mask)
    return int(v[cost[v].argmin()]) if len(v) else None


def views(a):
    for k, item in zip(REPEATS, (a[:, 0], a[:, 1], a.mean(1)), strict=True):
        yield k, item


def qualities(y, cost):
    check(cost.shape == (P, 2, len(COSTS)))
    data = []
    for (label, q), (_, v) in zip(views(y[0]), views(cost), strict=True):
        for j, t in enumerate(PROGRAMS):
            data.append(
                dict(
                    trial=label,
                    policy=t.key,
                    family=t.family,
                    fixed=int(FIXED[j]),
                    n=2048,
                    late_n=77,
                    hard_n=27,
                    **dict(zip(METRICS, map(float, q[j]), strict=True)),
                    **dict(zip(COSTS, map(float, v[j]), strict=True)),
                )
            )
    return data


def comparison(y, archive, cost):
    required = np.repeat(archive["reference"][:, None, :], 2, axis=1)
    live = y[:, EIGHT, :, :4]
    check(required.shape == live.shape)
    gates = []
    races = []
    for mode, target in zip(REFERENCE, (live, required, np.maximum(live, required)), strict=True):
        for eps in TOLERANCE:
            ok = eligible(y, target, eps)
            for i, t in enumerate(PROGRAMS):
                good = ok[1:, i]
                check((~good[~archive["valid"][1:]]).all())
                d = y[0, i, :, :4] - target[0]
                gates.append(
                    dict(
                        reference=mode,
                        tolerance=eps,
                        policy=t.key,
                        first=int(ok[0, i, 0]),
                        second=int(ok[0, i, 1]),
                        passed=int(ok[0, i].all()),
                        draws=len(good),
                        valid=int(archive["valid"][1:].sum()),
                        first_ok=int(good[:, 0].sum()),
                        second_ok=int(good[:, 1].sum()),
                        both_ok=int(good.all(1).sum()),
                        **{
                            "minimum_" + k: float(u)
                            for k, u in zip(METRICS[:4], d.min(0), strict=True)
                        },
                    )
                )
            for j, (label, row) in enumerate(views(cost)):
                take = ok[0, :, j] if j < 2 else ok[0].all(1)
                for key in ("outer", "inner"):
                    seconds = row[:, COSTS.index(key)]
                    setup = row[:, COSTS.index("outer_setup" if key == "outer" else "setup")]
                    for tag, mask in rivals().items():
                        winner = fastest(seconds, take, mask)
                        valid = winner is not None
                        mine = float(seconds[FOCUS])
                        other = float(seconds[winner]) if valid else 0
                        passed = bool(take[FOCUS])
                        races.append(
                            dict(
                                reference=mode,
                                tolerance=eps,
                                trial=label,
                                clock=key,
                                pool=tag,
                                competitors=int(mask.sum()),
                                eligible=int((mask & take).sum()),
                                subject=NAMES[FOCUS],
                                passes=int(passed),
                                winner="none" if not valid else NAMES[winner],
                                subject_s=mine,
                                best_s=other if valid else "",
                                speed=other / mine if valid else "",
                                reciprocal=mine / other if valid else "",
                                setup_s=float(setup[FOCUS]),
                                setup_bound=other / float(setup[FOCUS]) if valid else "",
                                service_allowed_s=0.5 * other - float(setup[FOCUS])
                                if valid
                                else "",
                                twice=int(valid and passed and other >= 2 * mine),
                            )
                        )
    return gates, races


def intervals(x):
    v = x[np.isfinite(x)]
    check(len(v) > 0)
    a, b, c, d = np.quantile(v, [0.025 / 4, 0.025, 0.975, 1 - 0.025 / 4])
    return dict(valid=len(v), lo=float(b), hi=float(c), sim_lo=float(a), sim_hi=float(d))


def paired(y, archive):
    tables = []
    for i, label in enumerate(REPEATS):
        q = y[:, :, i] if i < 2 else y.mean(2)
        mine = q[:, FOCUS]
        for tag in (*NAMES, "archive", "best_fixed", "best_any"):
            if tag == NAMES[FOCUS]:
                continue
            if tag == "archive":
                opponent = archive["reference"]
                size = 1
            elif tag in ("best_fixed", "best_any"):
                mask = rivals()["fixed" if tag == "best_fixed" else "all"]
                opponent = q[:, mask].max(1)
                size = int(mask.sum())
            else:
                opponent = q[:, NAMES.index(tag)]
                size = 1
            for j, k in enumerate(METRICS[: opponent.shape[1]]):
                diff = mine[:, j] - opponent[:, j]
                tables.append(
                    dict(
                        trial=label,
                        against=tag,
                        controls=size,
                        metric=k,
                        mine=float(mine[0, j]),
                        rival=float(opponent[0, j]),
                        delta=float(diff[0]),
                        seed=SEED,
                        draws=DRAWS,
                        **intervals(diff[1:]),
                    )
                )
    return tables


def reports(d, archive):
    check(set(d) == {"names", "count", "scores", "cost"} and tuple(d["names"]) == NAMES)
    v = d["cost"]
    check(np.isfinite(v).all() and (v >= 0).all() and FIXED.sum() == 20 and not FIXED[FOCUS])
    y = samples(d["count"], d["scores"], archive)
    table = qualities(y, v)
    gates, races = comparison(y, archive, v)
    return dict(quality=table, gates=gates, races=races, paired=paired(y, archive))
