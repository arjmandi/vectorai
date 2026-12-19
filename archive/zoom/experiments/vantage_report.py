"""Public paired estimates from elapsed calls and article counts, without any text."""

import sys
from collections import Counter

import numpy as np

from src.vantage_data import SIZES, require, table, write
from src.vantage_vote import FIXED, GROUP, LIMIT, QUEUED, READERS
from src.velocity_fit import DEPTHS
from src.velocity_store import check_seals

TRIALS = tuple(("serial", k) for k in READERS) + tuple(("queue", k) for k in QUEUED)
SEED = 271984
DRAWS = 10_000
STOP = [f"at{i}" for i in (*DEPTHS, 36)]
TIMES = ("writer", "reader", "total")
COUNT = (
    "n",
    "difficult",
    "correct",
    "hard",
    "fixed",
    "lost",
    "same",
    "same_hard",
    "moved",
    "helped",
    "hurt",
    "length",
    "tokens",
    "storage",
    "layers",
    "calls",
    "arithmetic",
    "padding_bound",
    "write_work",
    *STOP,
)
OBJECTIVES = ("human", "teacher", "joint")


def reshape(rows, trials=TRIALS):
    groups = {}
    for r in rows:
        mode, k = r["mode"], r["method"]
        i = int(r["article"])
        group = groups.setdefault(i, {})
        require((mode, k) in trials and (mode, k) not in group)
        group[mode, k] = r
    require(len(groups) > 0 and sorted(groups) == list(range(len(groups))))
    require(all(set(g) == set(trials) for g in groups.values()))
    x = {}
    sources = []
    cube = [[groups[i][key] for key in trials] for i in range(len(groups))]
    for rs in cube:
        sources.append(rs[0]["source"])
        require(all(r["source"] == sources[-1] for r in rs))
    for k in (*COUNT, *TIMES):
        ty = int if k in COUNT else float
        x[k] = np.asarray([[ty(r[k]) for r in rs] for rs in cube])
        require((x[k] >= 0).all() and np.isfinite(x[k]).all(), k)
    for k in ("n", "difficult", "length", "tokens"):
        require((x[k] == x[k][:, :1]).all())
    n, d = x["n"], x["difficult"]
    require(
        (n > 0).all() and (n >= d).all() and (x["reader"] > 0).all() and (x["writer"] > 0).all()
    )
    require((x["total"] == x["writer"] + x["reader"]).all())
    require(
        ((x["hard"] <= d) & (x["hard"] <= x["correct"]) & (x["correct"] - x["hard"] <= n - d)).all()
    )
    require(
        (
            (x["same_hard"] <= d)
            & (x["same_hard"] <= x["same"])
            & (x["same"] - x["same_hard"] <= n - d)
        ).all()
    )
    require((x["correct"] == x["correct"][:, :1] + x["fixed"] - x["lost"]).all())
    require((x["fixed"] + x["lost"] + x["same"] <= n).all() and (x["same"][:, 0] == n[:, 0]).all())
    require((sum(x[key] for key in STOP) == n).all())
    require((sum(x[key] * int(key[2:]) for key in STOP) == x["layers"]).all())
    require((x["moved"] <= n).all() and (x["hurt"] + x["helped"] <= x["moved"]).all())
    for j, (mode, k) in enumerate(trials):
        own = trials.index(("serial", k))
        depth = LIMIT if k in FIXED else 36
        require((x["storage"][:, j] == x["length"][:, j] * depth * 4096).all())
        require(
            (x["correct"][:, j] == x["correct"][:, own] + x["helped"][:, j] - x["hurt"][:, j]).all()
        )
        require((x["arithmetic"][:, j] == x["arithmetic"][:, own]).all())
        require((x["writer"][:, j] == x["writer"][:, own]).all())
        if mode == "serial":
            require((x["moved"][:, j] == 0).all() and (x["calls"][:, j] == n[:, j]).all())
        else:
            require((x["calls"][:, j] == (n[:, j] + GROUP - 1) // GROUP).all())
    return x, np.asarray(sources)


def eligibility(a):
    d, n = a["difficult"], a["n"]
    quality = (a["correct"] - a["correct"][:, :1]) * 100 >= -n
    quality &= ((a["hard"] - a["hard"][:, :1]) * 100 >= -d) & (d > 0)
    teacher = (n - a["same"]) * 100 <= n
    return dict(human=quality, teacher=teacher, joint=quality & teacher)


def ratio(num, den):
    num, den = np.broadcast_arrays(num, den)
    return np.divide(num, den, where=den > 0, out=np.full(den.shape, np.nan))


def paired(x, indices):
    """Integer sums, with a fixed addition order even for repeated articles."""
    return {k: v[indices].sum(axis=1) for k, v in x.items()}


def bands(key, v):
    good = np.isfinite(v[1:])
    lo, hi = np.quantile(v[1:][good], [0.025, 0.975]) if np.any(good) else (None, None)
    return {
        key: v[0] if np.isfinite(v[0]) else None,
        "lo_" + key: lo,
        "hi_" + key: hi,
        "valid_" + key: int(good.sum()),
    }


def totals(x, sources):
    for source in ["all", *sorted(set(sources))]:
        take = np.ones(len(sources), bool) if source == "all" else sources == source
        a = {k: v[take].sum(axis=0, keepdims=True) for k, v in x.items()}
        ok = eligibility(a)
        for j, (mode, k) in enumerate(TRIALS):
            r = {key: vals[0, j].item() for key, vals in a.items()}
            d = r["difficult"]
            yield dict(
                source=source,
                mode=mode,
                method=k,
                articles=int(take.sum()),
                **r,
                accuracy=r["correct"] / r["n"],
                hard_acc=r["hard"] / d if d else None,
                agreement=r["same"] / r["n"],
                mean_depth=r["layers"] / r["n"],
                prep_saving=1 - r["writer"] / a["writer"][0, 0],
                read_ratio=a["reader"][0, 0] / r["reader"],
                total_ratio=a["total"][0, 0] / r["total"],
                arithmetic_ratio=a["arithmetic"][0, 0] / r["arithmetic"],
                all_arithmetic=(a["arithmetic"][0, 0] + a["write_work"][0, 0])
                / (r["arithmetic"] + r["write_work"]),
                dense_bound=(r["arithmetic"] + r["padding_bound"]) / r["arithmetic"],
                **{t: int(flag[0, j]) for t, flag in ok.items()},
            )


def differences(a, j, ref):
    r = {}
    for key, denom in (("correct", "n"), ("hard", "difficult"), ("same", "n")):
        r.update(bands(key, ratio(a[key][:, j] - a[key][:, ref], a[denom][:, ref])))
    for key in (*TIMES, "arithmetic", "storage"):
        r.update(bands(key, a[key][:, ref] / a[key][:, j]))
    return r


def fastest(a, eligible, j, scope, cost):
    """Re-select among the other readers of the same kind on each resample."""
    choices = eligible & np.asarray(scope)[None, :]
    choices[:, j] = False
    paid = np.where(choices, a[cost], np.inf)
    who = np.argmin(paid, axis=1)
    valid = np.any(choices, axis=1)
    when = paid[np.arange(len(who)), who]
    relative = np.where(valid, when / a[cost][:, j], np.nan)
    return np.where(valid, who, -1), relative


def comparisons(x, draws=DRAWS):
    m = x["n"].shape[0]
    boot = np.random.default_rng(SEED).integers(0, m, (draws, m))
    a = paired(x, np.vstack([np.arange(m), boot]))
    ok = eligibility(a)
    for j, (mode, k) in enumerate(TRIALS):
        row = dict(mode=mode, method=k, seed=SEED, draws=draws)
        anchors = [
            ("serial", "native"),
            (mode, "tile"),
            ("serial", k),
            (mode, "change28"),
            (mode, "vote28"),
        ]
        for ref in dict.fromkeys(anchors):
            r = TRIALS.index(ref)
            yield (
                "effects",
                dict(**row, control_mode=ref[0], control=ref[1], **differences(a, j, r)),
            )
        native = differences(a, j, 0)
        scope = [m == mode for m, _ in TRIALS]
        for objective, eligible in ok.items():
            safe_human = (
                native["lo_correct"] >= -0.01
                and native["valid_hard"] == draws
                and native["lo_hard"] >= -0.01
            )
            safe_teacher = native["lo_same"] >= -0.01
            safe = dict(human=safe_human, teacher=safe_teacher, joint=safe_human and safe_teacher)[
                objective
            ]
            for cost in ("total", "reader"):
                which, v = fastest(a, eligible, j, scope, cost)
                stats = bands("speed", v)
                enough = eligible[0, j] and v[0] >= 2
                supported = (
                    enough and safe and stats["valid_speed"] == draws and stats["lo_speed"] >= 2
                )
                yield (
                    "challenge",
                    dict(
                        **row,
                        objective=objective,
                        cost=cost,
                        pass_quality=int(eligible[0, j]),
                        pass_resamples=int(eligible[1:, j].sum()),
                        lower_quality=int(safe),
                        other=TRIALS[which[0]][1] if which[0] >= 0 else None,
                        **stats,
                        two=int(enough),
                        supported=int(supported),
                    ),
                )
                for i, count in sorted(Counter(which[1:]).items()):
                    yield (
                        "winners",
                        dict(
                            **row,
                            objective=objective,
                            cost=cost,
                            other=TRIALS[i][1] if i >= 0 else None,
                            selected=count,
                        ),
                    )


def crossover(x):
    """Writer once plus t repetitions of the same mix. A projection, not a timing."""

    def total(k):
        return x[k].sum(axis=0)

    w, r = total("writer"), total("reader")
    for j, (mode, k) in enumerate(TRIALS):
        for i, (other, control) in enumerate(TRIALS):
            if i == j or (other != mode and i != 0):
                continue
            for factor in (1, 2):
                start, gain = factor * w[j] - w[i], r[i] - factor * r[j]
                # factor*our cost <= control iff t * gain >= start
                if gain > 0:
                    region = "above"
                    crossing = max(0.0, start / gain)
                elif gain < 0 and start <= 0:
                    region, crossing = "below", start / gain
                elif gain == 0 and start <= 0:
                    region, crossing = "all", None
                else:
                    region, crossing = "none", None
                yield dict(
                    mode=mode,
                    method=k,
                    control_mode=other,
                    control=control,
                    factor=factor,
                    region=region,
                    repetitions=crossing,
                    prep_debt=start,
                    per_repeat=gain,
                    after_one=(w[i] + r[i]) / (w[j] + r[j]),
                    after_ten=(w[i] + 10 * r[i]) / (w[j] + 10 * r[j]),
                    limit=r[i] / r[j],
                )


def main(check):
    check_seals(
        "VANTAGE-PLAN",
        "VANTAGE-INPUTS",
        "VANTAGE-DELIVERIES",
        "VANTAGE-GRADES",
        "VANTAGE-REPORT-CODE",
    )
    x, sources = reshape(table("books"))
    require((len(sources), x["n"][:, 0].sum()) == SIZES["dev"])
    stamps = table("deliveries")
    require(len(stamps) == len(sources))
    for i, stamp in enumerate(stamps):
        require(int(stamp["article"]) == i and int(stamp["checked"]) == x["n"][i, 0] * len(READERS))
        require(int(stamp["common"]) * 2 == x["storage"][i, TRIALS.index(("serial", "vote28"))])
        for k in QUEUED:
            require(int(stamp[k]) == x["moved"][i, TRIALS.index(("queue", k))])
    out = dict(summary=list(totals(x, sources)), crossover=list(crossover(x)))
    for key, row in comparisons(x):
        out.setdefault(key, []).append(row)
    for key, rows in out.items():
        write(key, rows, check)
        print("verified" if check else "wrote", key, len(rows))


if __name__ == "__main__":
    require(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")
