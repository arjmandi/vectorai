"""Check source returns, compute actual total and service-only times, and resample matched queues."""

import json
import sys

import numpy as np
import pandas as pd

from src.data import CACHE, RESULTS, squad
from src.selective import proposed

from .common import score, write
from .live import population

LEGACY = (
    "fixed1",
    "fixed2",
    "fixed4",
    "fixed8",
    "only",
    "fixed1r",
    "direct_0.015",
    "mixed_0.015",
    "joint_0.015",
)
TOTALS = (
    "reads",
    "tokens",
    "addresses",
    "scanned",
    "scan_padded",
    "padded",
    "states",
    "qkv",
    "dots",
    "linear",
    "exited",
    "forecast",
    "secondary",
    "followup_scans",
    "new_pairs",
    "new_tokens",
    "student_tokens",
)
ENDPOINTS = (("f1", 5), ("hit", 6), ("grounded", 7), ("em", 4))


def groups(split, d, rows):
    with np.load(CACHE / f"{split}-rank.npz") as f:
        ids = f["prior"][rows, :8]
        prior = f["b"][rows, :8]
    with np.load(CACHE / "aperture" / f"{split}_main_anchors.npz") as f:
        assert np.array_equal(f["ids"][rows], ids)
        logits = f["raw"][rows]
    target = ids == d.labels[rows, None]
    order = proposed(prior, logits, 2.0)[0]
    return dict(late=target[:, 3:].any(1), hard=np.take_along_axis(target, order, 1)[:, 3:].any(1))


def observed(a, data, rows):
    if a.shape != (len(rows), 13) or not np.isfinite(a).all() or not np.array_equal(a[:, 0], rows):
        raise ArithmeticError("Missing or repeated question rows")
    if np.any((a[:, 2] < 0) | (a[:, 2] >= a[:, 3]) | (a[:, 8] < 0) | (a[:, 9] < 0)):
        raise ArithmeticError("Unordered or empty span")
    j = a[:, 1].astype(int)
    if not np.array_equal(j == data.labels[rows], a[:, 6]):
        raise ArithmeticError("Incorrect source score")
    np.testing.assert_array_equal(a[:, 7], a[:, 5] * a[:, 6])
    if not np.array_equal(a[:, :4].astype(int), a[:, :4]):
        raise ValueError("Non-integer source boundary")


def distribution(x, units, repeats=4000):
    keys, idx = np.unique(units, return_inverse=True)
    if len(keys) == 0:
        return np.full((repeats, x.shape[1]), np.nan)
    block = np.zeros((len(keys), x.shape[1]))
    np.add.at(block, idx, x)
    size = np.bincount(idx)
    freq = np.random.default_rng(744).multinomial(
        len(keys), np.full(len(keys), 1 / len(keys)), repeats
    )
    return (freq @ block) / (freq @ size)[:, None]


def summarize(name, path=None, validation=False):
    target = path or name

    def csv(label):
        return pd.read_csv(RESULTS / f"{name}_{label}.csv")

    runtime = csv("runtime").iloc[0]
    n = int(runtime.requests)
    split = runtime.split
    data = squad(split)
    rows = population(data)[:n]
    if len(set(data.queries[j] for j in rows)) != n:
        raise ArithmeticError("Question collision")
    strata = groups(split, data, rows)
    cfg = csv("plan").set_index("method")
    setup = csv("setup").set_index("kind")
    events = csv("events")
    methods = cfg.index.tolist()
    vals = []
    panels = []
    scores = []
    costs = []
    time_by_block = []
    stages = []
    checked = {}
    with np.load(RESULTS / f"{name}.npz") as f:
        for key in methods:
            a = f[key]
            observed(a, data, rows)
            for i, j, b, e, em, f1 in a[:, :6]:
                loc = tuple(map(int, (i, j, b, e)))
                if loc not in checked:
                    q, d, s, stop = loc
                    text = data.docs[d][s:stop]
                    if not text or len(text) != stop - s:
                        raise ArithmeticError("Out-of-range quotation")
                    checked[loc] = score(text, data.refs[q])
                if checked[loc] != (em, f1):
                    raise ArithmeticError("Mismatch between source and saved scores")
            v = cfg.loc[key]
            meta = json.loads(v.settings)
            z = events[events.method == key].sort_values("block")
            assert np.array_equal(z.block, np.arange(len(z)))
            basis = setup.loc[v.kind]
            if z.n.sum() != n or z.tokens.sum() != a[:, 9].sum() or z.reads.sum() != a[:, 8].sum():
                raise ArithmeticError("Missing cost")
            cap = meta.get("op", meta).get("cap", 0)
            excess = (z.tokens - z.n * cap).max() if cap else 0
            if excess > 0:
                raise ArithmeticError("Overspent block")
            if "raw" in z and cap and z.raw.notna().any() and z.raw.sum() != z.tokens.sum():
                raise ArithmeticError("Missing input fees")
            by = z.seconds.to_numpy()
            basic = basis["write"] + basis["reload"]
            time_by_block.append(by)
            costs.append(basic)
            fees = {
                k: (z[k].fillna(0.0).sum() / n if k in z and z[k].notna().any() else np.nan)
                for k in TOTALS
            }
            state = dict(
                method=key,
                kind=v.kind,
                n=n,
                seconds=basic + by.sum(),
                service=by.sum(),
                setup=basic,
                service_ms=1000 * by.sum() / n,
                p95_block=np.quantile(by, 0.95),
                index=basis["bytes"],
                fixed=basis["fixed"] + v.get("policy", 0),
                cap=cap,
                max_excess=excess,
                **fees,
            )
            state.update({k: a[:, col].mean() for k, col in ENDPOINTS})
            for k, mask in strata.items():
                state[k] = a[mask, 5].mean() if mask.any() else np.nan
                state[k + "_hit"] = a[mask, 6].mean() if mask.any() else np.nan
                state[k + "_n"] = mask.sum()
            state["skip"] = (a[:, 8] == 0).mean()
            state["balanced"] = 0.6 * state["f1"] + 0.2 * (state["hard"] + state["late"])
            state["work"] = (
                fees["linear"] + 2 * fees["dots"] / 384.0 + np.nan_to_num(fees["forecast"])
            )
            marks = {k: z[k].sum() for k in z if k.startswith("time_")}
            if marks and abs(sum(marks.values()) - by.sum()) > 1.0e-6:
                raise ArithmeticError("Unassigned operations in timed service")
            stages.append(dict(method=key, **marks))
            panels.append(state)
            vals.append(a[:, :4].astype("i"))
            scores.append(a[:, 4:8])
    write(target, panels)
    if not validation:
        write(target + "_stages", stages)
    pd.DataFrame(
        [
            dict(
                name=target,
                methods=len(methods),
                n=n,
                results=n * len(methods),
                unique=len(checked),
                sources=len(data.docs),
                hard=strata["hard"].sum(),
                late=strata["late"].sum(),
            )
        ]
    ).to_csv(RESULTS / f"{target}_audit.csv", index=False)
    print("verified", len(checked), n, len(methods), flush=True)
    y = pd.DataFrame(panels).set_index("method")
    intervals(
        target,
        y,
        methods,
        np.stack(scores, axis=1),
        np.stack(vals),
        np.stack(time_by_block, axis=1),
        np.asarray(costs),
        data.cluster[rows],
        strata,
    )
    select(target, y)


def intervals(name, summary, methods, values, spans, prices, setup, groups_, strata):
    rng = np.random.default_rng(6643)
    weights = rng.multinomial(len(prices), np.full(len(prices), 1 / len(prices)), 4000)
    warm = weights @ prices
    cold = warm + setup
    stats = {k: distribution(values[:, :, col - 4], groups_) for k, col in ENDPOINTS}
    for k, mask in strata.items():
        stats[k] = distribution(values[mask, :, 1], groups_[mask])
    published = ["fixed8", "single_96", "single_112", "single_128", "direct_0.015", "mixed_0.015"]
    named = set(published)
    row0 = summary.loc["fixed8"]
    for gap in (0.0, 0.01):
        ok = (summary.f1 >= row0.f1 - gap) & (summary.hit >= row0.hit - gap)
        for mask in families(methods).values():
            q = summary[ok & mask]
            if len(q):
                named.add(q.seconds.idxmin())
    named.update(
        [
            s
            for s in methods
            if s.startswith(
                (
                    "scan_overall_primary",
                    "rescan_adaptive_primary",
                    "rescan_blind_adaptive_primary",
                    "return_",
                    "inside_primary_all",
                    "cut_primary",
                )
            )
        ]
    )
    rows = []
    for base in [s for s in methods if s in named]:
        j = methods.index(base)

        def pair(a, j=j):
            ratio = a[:, j : j + 1] / a
            return np.quantile(ratio, [0.025, 0.975], axis=0)

        left, right = pair(cold)
        wl, wh = pair(warm)
        limits = {
            k: np.quantile(v - v[:, j : j + 1], [0.025, 0.975], axis=0) for k, v in stats.items()
        }
        for i, k in enumerate(methods):
            x = summary.loc[k]
            y = summary.loc[base]
            row = dict(
                method=k,
                baseline=base,
                ratio=y.seconds / x.seconds,
                low=left[i],
                high=right[i],
                warm=y.service / x.service,
                warm_low=wl[i],
                warm_high=wh[i],
                changes=(spans[i] != spans[j]).any(1).sum(),
            )
            for key, order in limits.items():
                row.update(
                    {key: x[key] - y[key], key + "_low": order[0, i], key + "_high": order[1, i]}
                )
            rows.append(row)
    write(name + "_diff", rows)


def families(methods):
    return {
        "earlier": np.array([k in LEGACY and k != "fixed8" for k in methods]),
        "priced": np.array([k.startswith(("single_", "old_")) for k in methods]),
        "simple": np.array(
            [
                k.startswith(
                    ("single_", "old_", "scan_fixed", "scan_gap", "scan_limit", "scan_paper")
                )
                or k in LEGACY
                for k in methods
            ]
        ),
        "all": np.array([k != "fixed8" for k in methods]),
    }


def select(name, y):
    df = pd.read_csv(RESULTS / f"{name}_diff.csv")
    result = []
    ref = y.loc["fixed8"]
    for strict in (0.0, 0.01):
        grade = df[df.baseline == "fixed8"].set_index("method").loc[y.index]
        for kind, pass_ in (
            ("estimate", (y.f1 >= ref.f1 - strict) & (y.hit >= ref.hit - strict)),
            ("lower", (grade.f1_low >= -strict) & (grade.hit_low >= -strict)),
        ):
            for family, mask in families(y.index.tolist()).items():
                ok = y[mask & pass_]
                if not len(ok):
                    continue
                pick = ok.seconds.idxmin()
                v = ok.loc[pick]
                result.append(
                    dict(
                        floor=strict,
                        screen=kind,
                        family=family,
                        method=pick,
                        n=len(ok),
                        seconds=v.seconds,
                        service=v.service,
                        f1=v.f1,
                        hit=v.hit,
                        late=v.late,
                        hard=v.hard,
                        ratio=ref.seconds / v.seconds,
                        f1_low=grade.loc[pick, "f1_low"],
                        hit_low=grade.loc[pick, "hit_low"],
                    )
                )
    if result:
        write(name + "_leaders", result)
        print(pd.DataFrame(result).round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key == "smoke":
            summarize("queue_live", "focus_timing_smoke", True)
        elif key in ("test", "pilot"):
            summarize("focus_live_" + key)
        else:
            raise ValueError(key)
