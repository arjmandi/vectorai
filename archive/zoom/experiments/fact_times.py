"""Verify live CPU answers against sealed replay and aggregate service and setup costs."""

import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.fact_live import wire

from .common import write
from .fact_clock import policies
from .fact_evaluate import grading, scores
from .fact_roster import stream
from .fact_targets import CHEAP, DEEP
from .two_stats import draw

METRICS = (
    "em",
    "f1",
    "title",
    "sp_em",
    "sp_f1",
    "evi_em",
    "distinct_em",
    "joint_em",
    "joint_f1",
    "nested",
    "output",
)


def replay_source(group):
    if group == "peak":
        return {
            k: ("direct", "shortcut_alias")
            for k in ("pair", "fresh", "blind", "source", "raw", "prepaid")
        } | dict(
            graph=("direct", "average"),
            observe=("direct", "shortcut_observe"),
            direct=("reference", "local64-4"),
            none=("reference", "none"),
            novel=("reference", "novel"),
        )
    if group == "many":
        return dict(
            pair=("direct", "shortcut_alias"),
            graph=("direct", "average"),
            average=("sets", "fixed"),
            fixed=("sets", "fixed"),
            flow=("reference", "flow"),
            full=("reference", "flow"),
            short=("reference", "short"),
            direct=("reference", "direct"),
        )
    if group == "size":
        return dict(
            pair=("direct", "shortcut_alias"),
            direct=("reference", "local64-4"),
            flow128=("refsize", "flow128-4"),
            local128=("refsize", "local128-4"),
            attention=("refsize", DEEP),
        )
    if group == "switch":
        return dict(
            graph=("final", CHEAP + "_prior"),
            attention=("final", DEEP + "_prior"),
            **{a: ("discount", a) for a in ("none", "all")},
            **{a: ("discount", a + "_5") for a in ("confidence", "risk", "joint")},
        )
    raise ValueError(group)


def verify(name, group, rounds):
    refs = replay_source(group)
    if set(refs) != set(policies(group)):
        raise ValueError("Incomplete independent replay")
    data = dict(stream(name, "live_" + group + "_0"))
    for j in range(1, rounds):
        if data != dict(stream(name, "live_" + group + "_" + str(j))):
            raise ArithmeticError("Non-reproducible request")
    roster = sorted(data)
    checks = defaultdict(list)
    for k, (job, method) in refs.items():
        checks[job].append((k, method))
    verified = defaultdict(dict)
    for job, items in checks.items():
        for i, (ident, records) in enumerate(stream(name, job)):
            if i in data:
                verified[i]["id"] = ident
                for k, method in items:
                    verified[i][k] = wire(records[method])
            if i >= roster[-1]:
                break
    choices = list(policies(group))
    summaries = {k: [] for k in choices}
    for i, (row, q, key, guide) in enumerate(grading(name)):
        if i not in data:
            continue
        if verified[i]["id"] != q.qid or set(data[i]) != set(choices):
            raise ValueError("Check replay order")
        responses = {k: (*v, {}) for k, v in data[i].items()}
        metrics = scores(row, q, key, guide, responses)
        for k, r in metrics.items():
            same = int(wire(responses[k]) == verified[i][k]) if k in refs else -1
            r["same"] = same
            summaries[k].append(r)
        if i >= roster[-1]:
            break
    if not all(len(v) == len(data) for v in summaries.values()):
        raise ArithmeticError("Missing questions")
    arrays = {
        m: np.asarray([[r[m] for r in summaries[k]] for k in choices], "d").T
        for m in (*METRICS, "same")
    }
    np.savez_compressed(
        RESULTS / f"fact_{name}_live_{group}_scores.npz",
        methods=np.array(choices),
        roster=np.array(roster),
        **arrays,
    )
    return choices, roster, arrays


def pairs(group):
    if group == "peak":
        return [
            (k, "pair")
            for k in (
                "fresh",
                "blind",
                "source",
                "raw",
                "prepaid",
                "none",
                "novel",
                "direct",
                "observe",
                "graph",
            )
        ] + [("prepaid", "source")]
    if group == "many":
        return [(k, "flow") for k in ("short", "direct", "full", "average", "pair")] + [
            ("fixed", "average")
        ]
    if group == "switch":
        return [(k, "joint") for k in ("none", "all", "confidence", "risk", "attention", "graph")]
    return [(k, "pair") for k in ("flow128", "local128", "attention", "direct")]


def evaluate(name, group):
    prefix = f"fact_{name}_live_{group}"
    blocks = pd.read_csv(RESULTS / f"{prefix}_blocks.csv")
    setup = pd.read_csv(RESULTS / f"{prefix}_load.csv").set_index("method")
    journal = pd.read_csv(RESULTS / f"{prefix}_checks.csv")
    rounds = len(journal)
    if journal.digest.nunique() != 1 or sorted(journal.run) != list(range(rounds)):
        raise ValueError("Check repeated logs")
    choices, roster, stats = verify(name, group, rounds)
    n = len(roster)
    if not (journal.questions == n).all():
        raise ValueError("Check measured question counts")
    builds = {m: 0.0 for m in choices}
    if group == "peak":
        cost = pd.read_csv(RESULTS / f"{prefix}_prepay.csv")
        builds.update(cost.groupby("method").seconds.mean().to_dict())
    output = []
    key = blocks.groupby(["method", "run"]).sum(numeric_only=True).reset_index()
    times = {}
    raw = {}
    for i, m in enumerate(choices):
        part = key[key.method == m]
        if len(part) != rounds or not (part.questions == n).all():
            raise ArithmeticError("Missing work")
        means = part.mean(numeric_only=True).drop(["run", "rank", "block"]).to_dict()
        t = blocks[blocks.method == m]
        seconds = means.pop("seconds")
        price = seconds + builds[m]
        elapsed = price + setup.loc[m, "seconds"]
        grades = {k: v[:, i].mean() for k, v in stats.items() if k != "same"}
        checked = stats["same"][:, i]
        same = int((checked == 1).sum())
        different = int((checked == 0).sum())
        output.append(
            dict(
                method=m,
                n=n,
                runs=rounds,
                **grades,
                **means,
                verified=same,
                drift=different,
                setup=setup.loc[m, "seconds"],
                build=builds[m],
                warm=seconds,
                service=price,
                including_setup=elapsed,
                minimum=part.seconds.min(),
                maximum=part.seconds.max(),
                p95_ms_per_question=np.quantile(t.seconds / t.questions * 1000, 0.95),
                files=setup.loc[m, "storage"],
            )
        )
        print(
            m,
            n,
            "changed",
            different,
            "checked",
            same + different,
            round(price, 4),
            *[round(100 * grades[u], 3) for u in ("em", "sp_em", "evi_em", "joint_em")],
            flush=True,
        )
        raw[m] = t.groupby("block").seconds.mean().to_numpy()
        times[m] = price
    write(prefix, output)
    cases = pd.read_csv(RESULTS / f"fact_{name}_cases.csv").iloc[roster]
    unit = cases.component.to_numpy()
    values = []
    slots = []
    timing = []
    for a, b in pairs(group):
        ia, ib = choices.index(a), choices.index(b)
        for measure in METRICS:
            delta = stats[measure][:, ia] - stats[measure][:, ib]
            values.append(delta)
            slots.append((a, b, measure))
        p, q = raw[a], raw[b]
        if len(p) != len(q):
            raise ArithmeticError("Unpaired blocks")
        rng = np.random.default_rng(71963)
        ix = rng.integers(len(p), size=(10000, len(p)))
        one, two = p[ix].sum(axis=1), q[ix].sum(axis=1)
        for label, x, y in (
            ("service", builds[a], builds[b]),
            ("warm", 0.0, 0.0),
            ("setup", builds[a] + setup.loc[a, "seconds"], builds[b] + setup.loc[b, "seconds"]),
        ):
            ratio = (two + y) / (one + x)
            lo, hi = np.quantile(ratio, [0.025, 0.975])
            timing.append(
                dict(
                    method=a,
                    reference=b,
                    scope=label,
                    n=n,
                    blocks=len(p),
                    passes=rounds,
                    time=p.sum() + x,
                    base=q.sum() + y,
                    ratio=(q.sum() + y) / (p.sum() + x),
                    lo=lo,
                    hi=hi,
                )
            )
    write(prefix + "_timing", timing)
    _, inv, counts = np.unique(unit, return_inverse=True, return_counts=True)
    total = np.zeros((len(counts), 1 + len(values)))
    np.add.at(total, inv, np.column_stack([np.ones(n), *values]))
    draws = np.vstack(list(draw(total, 11506, n=2500)))
    effects = []
    for j, (a, b, metric) in enumerate(slots):
        v = values[j]
        lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
        effects.append(
            dict(
                method=a,
                reference=b,
                metric=metric,
                n=n,
                groups=len(counts),
                largest=counts.max(),
                delta=v.mean(),
                lo=lo,
                hi=hi,
                higher=int((v > 0).sum()),
                lower=int((v < 0).sum()),
            )
        )
    write(prefix + "_effects", effects)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        evaluate(sys.argv[1], job)
