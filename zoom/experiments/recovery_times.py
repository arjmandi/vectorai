"""Independent accounting and article- and block-paired comparisons from timed calls."""

import hashlib
import json
import sys
from dataclasses import dataclass

import numpy as np
import orjson
import pandas as pd

from src.data import CACHE, OUT, RESULTS, squad
from src.selective import proposed

from .common import score, write
from .recovery_panels import RANGES, read, workload

MAIN = "need_core_protected"
BASE = "fixed8"
DIRECT = "open_reference_entry"
NOP = MAIN + "_use_once"
METRICS = ("f1", "hit", "late", "hard", "em", "grounded", "match", "skip")
CONTROL = (
    BASE,
    DIRECT,
    MAIN,
    NOP,
    MAIN + "_use_direct",
    MAIN + "_use_without",
    MAIN + "_use_path",
    "single_128",
    "scan_overall_primary_112",
    "alternative_protected",
    "open_faithful_3",
)
METER = (
    "reads",
    "tokens",
    "scanned",
    "padded",
    "secondary",
    "opening_tokens",
    "reread",
    "repeated_tokens",
    "addresses",
)


@dataclass
class Panel:
    name: str
    methods: list
    fixed: np.ndarray
    clock: np.ndarray
    values: np.ndarray
    cluster: np.ndarray
    records: list
    answers: np.ndarray


def trace(split, source, ids, proposals):
    n = len(ids)
    if proposals.shape != (n, 2, 8) or proposals.dtype.kind not in "iu":
        raise ValueError("Invalid trace")
    choices, order = proposals[:, 0], proposals[:, 1]
    if (
        choices.min() < 0
        or choices.max() >= len(source.docs)
        or not (np.diff(np.sort(choices, axis=1), axis=1) > 0).all()
        or not np.all(np.sort(order, axis=1) == np.arange(8))
    ):
        raise ValueError("Invalid order")
    relevant = choices == source.labels[ids, None]
    late = relevant[:, 3:].any(1)
    hard = np.take_along_axis(relevant, order, axis=1)[:, 3:].any(1)
    if split == "test":
        with np.load(CACHE / "test-rank.npz") as f:
            old = f["prior"][ids, :8]
            p = f["b"][ids, :8]
        with np.load(CACHE / "aperture" / "test_main_anchors.npz") as f:
            assert np.array_equal(f["ids"][ids], old)
            ix = proposed(p, f["raw"][ids], 2.0)[0]
        real = old == source.labels[ids, None]
        late_old = real[:, 3:].any(1)
        hard_old = np.take_along_axis(real, ix, 1)[:, 3:].any(1)
        write(
            "recovery_live_test_orders",
            [
                dict(
                    n=n,
                    order_changes=(ix != order).any(1).sum(),
                    id_changes=(old != choices).any(1).sum(),
                    late_old=late_old.sum(),
                    hard_old=hard_old.sum(),
                    late=late.sum(),
                    hard=hard.sum(),
                    late_changed=(late_old != late).sum(),
                    hard_changed=(hard_old != hard).sum(),
                )
            ],
        )
    return late, hard


def check_answers(a, source, ids, seen):
    if (
        a.shape != (len(ids), 13)
        or not np.isfinite(a).all()
        or not np.array_equal(a[:, 0], ids)
        or not np.array_equal(a[:, 6], source.labels[ids] == a[:, 1])
        or not np.array_equal(a[:, 7], a[:, 5] * a[:, 6])
        or np.any(a[:, 8:10] < 0)
    ):
        raise ValueError("Invalid answer log")
    locations = a[:, :4].astype(int)
    if not np.array_equal(a[:, :4], locations):
        raise ValueError("Fractional offset")
    for row, (i, j, b, e) in enumerate(locations):
        key = (i, j, b, e)
        if key not in seen:
            if not (0 <= j < len(source.docs) and 0 <= b < e <= len(source.docs[j])):
                raise ValueError("Invalid location")
            text = source.docs[j][b:e]
            if not text.strip():
                raise ValueError("Missing answer")
            seen[key] = score(text, source.refs[i])
        if seen[key] != tuple(a[row, 4:6]):
            raise ValueError("Disagreement on source text")


def inspect(job):
    source = (
        next(q for k, q in read() if k == job)
        if job in RANGES
        else squad("check" if job == "pilot" else job)
    )
    name = "recovery_live_" + job

    def load(what):
        return pd.read_csv(RESULTS / (name + "_" + what + ".csv"))

    runtime = load("runtime").iloc[0]
    plan = load("plan").set_index("method")
    spec = json.loads((OUT / "recovery-live.json").read_bytes())["methods"]
    keys = list(plan.index)
    if keys != list(spec) or len(keys) != runtime.methods:
        raise ValueError("Changed menu")
    events = load("events")
    setup = load("setup").set_index("kind")
    if len(events) != len(events.drop_duplicates(["method", "block"])):
        raise ValueError("Duplicate block")
    if set(events.method) != set(keys) or not all(
        sorted(g.position) == list(range(len(keys))) for _, g in events.groupby("block")
    ):
        raise ValueError("Incorrect clock")
    n = int(runtime.requests)
    ids = workload(source)[:n]
    if n != (128 if job == "pilot" else 10_000):
        raise ValueError("Wrong workload")
    if job in RANGES:
        row = pd.read_csv(RESULTS / "recovery_panels.csv").set_index("panel").loc[job]
        if (
            hashlib.sha256("\n".join(source.ids[i] for i in ids).encode()).hexdigest()
            != row.ordered_ids
            or hashlib.sha256(orjson.dumps(source.docs)).hexdigest() != row.documents
        ):
            raise ValueError("Changed panel")
    charged = []
    times = []
    measures = []
    seen = {}
    ledger = []
    messages = []
    phases = []
    with np.load(RESULTS / (name + ".npz")) as f:
        if set(f.files) != set(keys) | {"proposals"}:
            raise ValueError("Missing method")
        late, hard = trace(job, source, ids, f["proposals"])
        b = f[BASE]
        for k in keys:
            a = f[k]
            check_answers(a, source, ids, seen)
            messages.append(a[:, 1:7])
            match = (a[:, 1:4] == b[:, 1:4]).all(1)
            measures.append(
                np.column_stack(
                    [
                        a[:, 5],
                        a[:, 6],
                        np.where(late, a[:, 5], np.nan),
                        np.where(hard, a[:, 5], np.nan),
                        a[:, 4],
                        a[:, 7],
                        match,
                        a[:, 11],
                    ]
                )
            )
            v = plan.loc[k]
            cfg = spec[k]
            if json.loads(v.settings) != cfg or v.kind != cfg["kind"]:
                raise ValueError("Configuration mismatch")
            z = events[events.method == k].sort_values("block")
            start = np.arange(0, n, int(runtime.block))
            if (
                not np.array_equal(z.block, np.arange(len(start)))
                or (z.seconds <= 0).any()
                or not np.array_equal(z.n, np.minimum(runtime.block, n - start))
                or not np.array_equal(z.tokens, np.add.reduceat(a[:, 9], start))
                or not np.array_equal(z.reads, np.add.reduceat(a[:, 8], start))
            ):
                raise ValueError("Uncharged work")
            cap = cfg.get("op", {}).get("cap", 0)
            if cap and (z.tokens > z.n * cap).any():
                raise ValueError("Block overspend")
            if "recovery" in cfg:
                if (
                    (z.waves > 2).any()
                    or (z.padded < z.tokens).any()
                    or not np.array_equal(z.raw, z.tokens)
                    or not np.array_equal(z.pairs, z.reads)
                    or (z.repeated_tokens + z.opening_tokens > z.tokens).any()
                ):
                    raise ValueError("Missing charge")
            if "reopen" in cfg and not np.array_equal(
                z.reads, np.floor(z.n * cfg["reopen"]["cap"])
            ):
                raise ValueError("Wrong number of reopening calls")
            t = setup.loc[v.kind]
            charged.append(t["write"] + t["reload"])
            times.append(z.seconds.to_numpy())
            record = {m: z[m].sum(min_count=1) if m in z else np.nan for m in METER}
            ledger.append(dict(n=n, index=t["bytes"], fixed=t.fixed + v.policy, **record))
            phase = {c: z[c].sum(min_count=1) for c in z if c.startswith("time_")}
            if abs(np.nansum(list(phase.values())) - z.seconds.sum()) > 1e-5:
                raise ValueError("Uncharged stage")
            phases.append(dict(method=k, total=z.seconds.sum(), **phase))
    write(name + "_phases", phases)
    return Panel(
        job,
        keys,
        np.array(charged),
        np.column_stack(times),
        np.stack(measures, 1),
        source.cluster[ids],
        ledger,
        np.stack(messages, 1),
    )


def amounts(x, groups):
    """Sufficient statistics. Missingness is shared by all methods."""
    if not np.array_equal(np.isnan(x), np.broadcast_to(np.isnan(x[:, :1]), x.shape)):
        raise ValueError("Method-dependent evaluation stratum")
    _, idx = np.unique(groups, return_inverse=True)
    total = np.zeros((idx.max() + 1, *x.shape[1:]))
    count = np.zeros((len(total), 1, x.shape[2]))
    np.add.at(total, idx, np.nan_to_num(x))
    np.add.at(count, idx, np.isfinite(x[:, :1]))
    return total, count


def quotient(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype="d"), where=(b > 0))


def sample(groups, trials=5000, seed=214071):
    """Stratified bootstrap. Row zero is always the observed statistic."""
    rng = np.random.default_rng(seed)
    sums = counts = timer = 0
    for p in groups:

        def weights(n):
            return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), trials)])

        a, b = amounts(p.values, p.cluster)
        w = weights(len(a))
        sums = sums + (w @ a.reshape(len(a), -1)).reshape(trials + 1, *a.shape[1:])
        counts = counts + (w @ b[:, 0, :])[:, None, :]
        timer = timer + weights(len(p.clock)) @ p.clock + p.fixed
    return quotient(sums, counts), timer, counts[0, 0].astype(int)


def ci(record, k, x):
    data = x[1:][np.isfinite(x[1:])]
    lo, hi = np.quantile(data, [0.025, 0.975]) if data.size else (np.nan, np.nan)
    record.update({k: x[0], k + "_low": lo, k + "_high": hi})


def summary(panels, job):
    label = "recovery_live_" + job
    names = panels[0].methods
    if not all(p.methods == names for p in panels):
        raise ValueError("Changed methods across tests")
    index = names.index
    rates, clock, counts = sample(panels)
    n = counts[0]
    responses = np.concatenate([p.answers for p in panels])
    records = []
    comparisons = []
    fixed = sum(p.fixed for p in panels)
    for i, k in enumerate(names):
        book = [p.records[i] for p in panels]
        costs = {m: sum(b[m] for b in book) / n for m in METER}
        delta = rates[:, i] - rates[:, index(BASE)]
        dif = delta[0]
        row = dict(
            method=k,
            n=n,
            seconds=clock[0, i],
            service=clock[0, i] - fixed[i],
            setup=fixed[i],
            index=sum(b["index"] for b in book),
            fixed=max(b["fixed"] for b in book),
            **costs,
            late_n=counts[2],
            hard_n=counts[3],
            **dict(zip(METRICS, rates[0, i], strict=True)),
            ordinary=bool((dif[:2] >= -0.01).all()),
            strict=bool((dif[:2] >= 0).all()),
            protected=bool((dif[:4] >= -0.01).all()),
            all_strict=bool((dif[:4] >= 0).all()),
            old_ratio=clock[0, index(DIRECT)] / clock[0, i],
            full_ratio=clock[0, index(BASE)] / clock[0, i],
        )
        records.append(row)
        a = responses[:, i]
        for ref in dict.fromkeys((*CONTROL, *names) if k == MAIN else CONTROL):
            if k == ref:
                continue
            j = index(ref)
            b = responses[:, j]
            same = (a[:, :3] == b[:, :3]).all(1)
            if not np.array_equal(a[same, 3:], b[same, 3:]):
                raise ValueError("Equal answer scored differently")
            result = dict(
                method=k,
                baseline=ref,
                n=n,
                changes=int((~same).sum()),
                source_changes=int((a[:, 0] != b[:, 0]).sum()),
                helped=(a[:, 4] > b[:, 4]).sum(),
                hurt=(a[:, 4] < b[:, 4]).sum(),
            )
            ci(result, "ratio", clock[:, j] / clock[:, i])
            ci(result, "warm", (clock[:, j] - fixed[j]) / (clock[:, i] - fixed[i]))
            for t, metric in enumerate(METRICS):
                ci(result, metric, rates[:, i, t] - rates[:, j, t])
            comparisons.append(result)
    write(label, records)
    write(label + "_diff", comparisons)
    frame = pd.DataFrame(records).set_index("method")
    comp = pd.DataFrame(comparisons)
    actual = frame.loc[MAIN]

    def d(k):
        return comp[(comp.method == MAIN) & (comp.baseline == k)].iloc[0]

    guard = all(d(BASE)[k + "_low"] >= -0.01 for k in METRICS[:4])
    outcomes = []
    for rule in ("ordinary", "strict", "protected", "all_strict"):
        for pool, eligible in [
            (
                "existing",
                [
                    k
                    for k in names
                    if k.startswith(
                        ("fixed", "single", "scan", "rescan", "only", "open_", "direct_")
                    )
                ],
            ),
            ("all_other", [k for k in names if k != MAIN]),
        ]:
            f = frame.loc[eligible]
            valid = f[f[rule]]
            if valid.empty:
                continue
            winner = valid.seconds.idxmin()
            outcomes.append(
                dict(
                    rule=rule,
                    pool=pool,
                    qualified=actual[rule],
                    competitors=len(valid),
                    quickest=winner,
                    seconds=valid.loc[winner, "seconds"],
                    ratio=d(winner).ratio,
                    joint_lower=guard,
                    leading_speed_lower=d(DIRECT).ratio_low,
                    joint_pass=guard and d(DIRECT).ratio_low >= 2,
                    reopen_gain=d(NOP).f1,
                    reopen_lower=d(NOP).f1_low,
                    reopen_upper=d(NOP).f1_high,
                )
            )
    if outcomes:
        write(label + "_criteria", outcomes)
    print(
        job,
        n,
        counts[2:4],
        "primary",
        round(actual.seconds, 2),
        "full ratio",
        round(actual.full_ratio, 3),
        "old ratio",
        round(actual.old_ratio, 3),
        "quality",
        np.round(rates[0, index(MAIN), :4], 4),
        "joint",
        guard and d(DIRECT).ratio_low >= 2,
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        grades = [inspect(one) for one in (RANGES if job == "combined" else (job,))]
        summary(grades, job)
