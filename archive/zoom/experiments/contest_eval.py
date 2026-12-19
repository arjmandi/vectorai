"""Frozen stopping, matched one-step comparisons and grouped uncertainty."""

import sys
from dataclasses import replace
from time import perf_counter as clock

import numpy as np

from src.contest_reader import Policy
from src.frontier import upper

from .common import write
from .contest_select import Panel, chosen, nets
from .value_read import Calls

CORE = (
    "all_primary",
    "all_exact",
    "all_one",
    "exact_teacher_primary",
    "like_teacher_primary",
    "one_teacher_primary",
    "direct_primary",
    "confidence_primary",
    "independent_teacher_primary",
    "adaptive_primary",
    "next_primary",
    "batch_primary",
    "mirror",
    "flat_primary",
)
BASE = (
    "full",
    "single_80",
    "single_96",
    "single_112",
    "single_128",
    "fixed8",
    "direct_primary",
    "confidence_primary",
    "like_teacher_primary",
    "one_teacher_primary",
    "exact_teacher_primary",
    "batch_primary",
    "adaptive_primary",
    "next_primary",
    "mirror",
    "compare_batch",
    "compare_independent",
    "compare_next",
)


def profiles(calls):
    keep = {}
    for limit in (80, 96, 112, 128):
        p = Panel(calls, limit, (None, None))
        _, out = p.record(Policy("full"))
        keep[f"single_{limit}"] = out
    for d in (1, 2, 4, 8):
        keep[f"fixed{d}"] = dict(
            score=calls.baseline(d), tokens=calls.raw[:, :d, 3, 6].sum(1), reads=np.full(calls.n, d)
        )
    return keep


def contrasts(calls, src, limit):
    keys = list(src)
    src = {k: src[k] for k in keys}
    logs = []
    grouped = np.unique(calls.cluster, return_inverse=True)[1]
    n = grouped.max() + 1
    rng = np.random.default_rng(576548)
    q = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=5000)])

    def avg(raw, mask=None):
        value = np.zeros((n, len(keys)))
        take = np.ones(len(grouped), bool) if mask is None else mask
        np.add.at(value, grouped[take], raw[take])
        u = q @ value
        d = q @ np.bincount(grouped[take], minlength=n)
        return np.divide(u, d[:, None], out=np.full_like(u, np.nan), where=d[:, None] > 0)

    cost = avg(np.stack([src[k]["tokens"] for k in keys], axis=1))
    readings = avg(np.stack([src[k]["reads"] for k in keys], axis=1))
    values = np.stack([src[k]["score"] for k in keys], axis=1)
    summary = dict(
        tokens=cost,
        reads=readings,
        em=avg(values[:, :, 0]),
        f1=avg(values[:, :, 1]),
        hit=avg(values[:, :, 2]),
        supported=avg(values[:, :, 3]),
        late=avg(values[:, :, 1], calls.late),
        hard=avg(values[:, :, 1], calls.hard),
    )
    for k in CORE:
        j = keys.index(k)
        for ref in BASE:
            if k == ref:
                continue
            idx = keys.index(ref)
            for metric, v in summary.items():
                dist = v[:, j] - v[:, idx]
                lo, hi = np.nanquantile(dist[1:], [0.025, 0.975])
                logs.append(
                    dict(
                        cap=limit,
                        method=k,
                        base=ref,
                        metric=metric,
                        estimate=v[0, j],
                        control=v[0, idx],
                        diff=dist[0],
                        lo=lo,
                        hi=hi,
                        nvalid=np.isfinite(dist[1:]).sum(),
                    )
                )
    # Include the strongest retrospective mixture at mean cost of the new schedules.
    fixed = [keys.index(k) for k in ("prior", "fixed1", "fixed2", "fixed4", "fixed8")]
    ids = [keys.index(k) for k in CORE]
    for unit, x in (("calls", readings), ("tokens", cost)):
        for metric in ("f1", "hit"):
            m = summary[metric]
            rival = upper(x[:, fixed], m[:, fixed], x[:, ids]).value
            for i, k in enumerate(CORE):
                dist = m[:, ids[i]] - rival[:, i]
                lo, hi = np.quantile(dist[1:], [0.025, 0.975])
                logs.append(
                    dict(
                        cap=limit,
                        method=k,
                        base="fixed_" + unit,
                        metric=metric,
                        estimate=m[0, ids[i]],
                        control=rival[0, i],
                        diff=dist[0],
                        lo=lo,
                        hi=hi,
                        nvalid=5000,
                    )
                )
    return logs


def plan():
    names, settings = chosen()
    teacher = settings[names["exact_teacher_primary"]]
    payoff = settings[names["adaptive_primary"]]
    if teacher.method != "optimal" or payoff.method != "adaptive":
        raise ValueError("Check locked selections")
    for role, rule in (
        ("mirror", replace(teacher, method="one")),
        *[
            ("compare_" + k, replace(payoff, method=k))
            for k in ("next", "batch", "independent", "flat")
        ],
    ):
        names[role] = rule.name
        settings[rule.name] = rule
    return names, settings


def run(split):
    x = Calls(split)
    refs = profiles(x)
    predictors = nets()
    log = []
    diff = []
    grid = []
    names, settings = plan()
    for cap in (128, 96):
        started = clock()
        p = Panel(x, cap, predictors)
        tables = {}
        observations = {}
        for name, cfg in settings.items():
            row, reply = p.record(cfg)
            if cfg.method == "adaptive":
                other, detail = p.record(cfg, False)
                for k, v in detail.items():
                    np.testing.assert_array_equal(v, reply[k])
                row.update(unpruned=other["seconds"], unpruned_nodes=other["nodes"])
            else:
                row.update(unpruned=0.0, unpruned_nodes=0)
            tables[name] = row
            observations[name] = reply
        records = {k: observations[v] for k, v in names.items()}
        for k in records:
            log.append(dict(role=k, **tables[names[k]]))
        for fld in ("rank", "width", "tokens", "quote"):
            np.testing.assert_array_equal(records["full"][fld], refs[f"single_{cap}"][fld])
        for role in ("exact_teacher_primary", "like_teacher_primary", "one_teacher_primary"):
            cfg = settings[names[role]]
            ref = records[role]
            for bins in (1, 2, 4, 8, 16):
                row, r = p.record(replace(cfg, bins=bins))
                grid.append(
                    dict(
                        role=role,
                        patterns=(ref["steps"] != r["steps"]).any(1).sum(),
                        answers=(ref["quote"] != r["quote"]).any(1).sum(),
                        token_delta=(r["tokens"] - ref["tokens"]).sum(),
                        **row,
                    )
                )
        diff.extend(contrasts(x, {**records, **refs}, cap))
        tag = "contest_replay_" + split
        write(tag, log)
        write(tag + "_diff", diff)
        write(tag + "_mesh", grid)
        for k in ("full", "all_primary", "exact_teacher_primary", "adaptive_primary"):
            o = tables[names[k]]
            print(
                split,
                cap,
                k,
                *[round(float(o[j]), 5) for j in ("work", "f1", "hit", "hard_f1")],
                round(clock() - started, 2),
                flush=True,
            )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("check", "test", "adv")
        run(job)
