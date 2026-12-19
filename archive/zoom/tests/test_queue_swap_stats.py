from copy import deepcopy

import numpy as np
import pytest

from experiments.queue_swap_grade import check_gap
from src.queue_swap import ARMS, DIRECT, PANELS, REPS, order, recipe, select
from src.queue_swap_stats import (
    BASE,
    MENUS,
    PRIMARY,
    STAGES,
    TAGS,
    clocks,
    ratios,
    report,
    resample,
)
from src.queue_swap_stats import select as cheapest


def test_paired_article_bootstrap_keeps_size_and_identical_runs():
    w = resample([2, 4, 3], 211)
    assert w.shape == (212, 9)
    assert (w[0] == 1).all()
    for a, b in [(0, 2), (2, 6), (6, 9)]:
        assert (w[:, a:b].sum(1) == b - a).all()
    x = np.arange(len(TAGS) * len(ARMS) * 9, dtype=float).reshape(len(ARMS), 9, -1)
    x[:, :, :3] = 1
    x[1] = x[0]
    out = ratios(x, w)
    assert out["f1"][0, 0] == x[0, :, TAGS.index("f1")].mean()
    assert np.all(out["f1"][:, 0] == out["f1"][:, 1])


def test_cheapest_reselected_and_no_self_comparison():
    eligibility = np.ones((4, len(ARMS)), bool)
    t = np.ones(len(ARMS)) * 100
    t[BASE] = 60
    t[PRIMARY] = 1
    i, j = map(ARMS.index, ("earlier", "site_fixed"))
    t[i], t[j] = 40, 35
    eligibility[1:, j] = False
    eligibility[2:, i] = False
    t[ARMS.index("bound")] = 10
    k, n = cheapest(eligibility, t, DIRECT)
    assert k.tolist() == [j, i, BASE, BASE]
    assert n[1] == n[0] - 1 and n[-1] == n[0] - 2
    assert (cheapest(eligibility, t, MENUS["all"])[0] == ARMS.index("bound")).all()
    with pytest.raises(ValueError):
        cheapest(eligibility, t, ARMS)


def test_gap_receipt_including_tied_rank_and_no_unbought_answer():
    z = np.array([[4, 4, 3, 2, 1, 1, 1, 1], [0, 2, 1, 1, 1, 7, 9, 8], [3] * 8], dtype="f")
    i, j, n = select(z)
    t = np.zeros(3, "u4")
    for a, b in zip(i, j, strict=True):
        t[a] |= np.uint32(b + 1) << np.uint32(4 * next(k for k in range(8) if t[a] >> (4 * k) == 0))
    p = np.full((3, 8, 7), np.nan)
    p[i, j] = 0.0
    v = dict(
        gap_score=z, gap_prior=z, gap_count=n, paid=p, trace=t, allowed=t, code=np.array([1, 13, 1])
    )
    assert check_gap("adaptive_prior", v).tolist() == [2, 3, 1]
    for k in ("code", "trace", "gap_count"):
        with pytest.raises(ValueError):
            check_gap("adaptive_prior", {**v, k: v[k] + 1})


def fixture():
    tables = {k: [] for k in ("indices", "services", "waves")}
    values = {j: np.zeros((2, len(ARMS), 2, len(TAGS))) for j in PANELS}
    for job in PANELS:
        for rep in REPS:
            for c in ("field", "single", "direct"):
                tables["indices"].append(
                    dict(
                        panel=job,
                        rep=rep,
                        solver="metal",
                        category=c,
                        docs=120,
                        tokens=50_000,
                        load=2,
                        index_bytes=56000,
                        setup=2,
                        outer_setup=3,
                        build=1,
                        reopen=1,
                    )
                )
            for r, name in enumerate(order(job, rep), 1):
                plan = recipe(name)
                n = 10000
                calls = n * (8 if name == "eight" else 1)
                prop = n if plan.service in ("queue", "length", "bound") else 0
                elapsed = 10 if name == "earlier" else 22 if name == "queue" else 50
                stages = {k: 0.0 for k in STAGES}
                stages["reading"] = elapsed - 3
                stages["format"] = 1
                stages["retrieval"] = 2
                lead = dict(panel=job, rep=rep, slot=r, method=name)
                tables["services"].append(
                    dict(
                        **lead,
                        n=n,
                        category=plan.category,
                        peak=789,
                        **stages,
                        setup=3,
                        outer=elapsed + 1,
                        total=elapsed + 4,
                        warmup=0.3,
                        elapsed=elapsed,
                        agreed=calls,
                        calls=calls,
                        tokens=8 * calls,
                        padded=8 * calls,
                        batches=(calls + 31) // 32,
                        waves=1,
                        proposals=prop,
                        repairs=0,
                        proposed_tokens=8 * prop,
                        proposal_pad=8 * prop,
                        infer=0,
                        decode=0,
                        ids_sha="test",
                        prompt_sha="p",
                        question_sha="q",
                        order_sha="o",
                        spatial_queries=n * (plan.spatial != "field"),
                        passage_solves_replaced=n
                        * (plan.proposal in ("exchange_zero", "exchange_step")),
                    )
                )
                tables["waves"].append(
                    dict(
                        **lead,
                        step=1,
                        count=calls,
                        tokens=8 * calls,
                        padded=8 * calls,
                        batches=(calls + 31) // 32,
                    )
                )
                take = values[job][rep - 1, ARMS.index(name)]
                for b in range(2):
                    row = dict(
                        n=5000,
                        n_late=35,
                        n_hard=35,
                        exact=3100,
                        f1=4000,
                        source=4000,
                        identical=5000,
                        reads=calls // 2,
                        cost=4 * calls,
                        late=3,
                        hard=3,
                        supported=3500,
                    )
                    if name == "queue":
                        row["f1"] -= 40 if b else 10
                    if name == "earlier":
                        row["hard"] -= 1
                    row["buy" + str(calls // n)] = 5000
                    take[b] = [row.get(k, 0) for k in TAGS]
    return tables, values


def test_different_quality_gates_and_pooled_price():
    tables, arrays = fixture()
    out = report(tables, arrays, draws=19)
    q = [
        r
        for r in out["choice"]
        if r["panel"] == "pooled" and r["repeat"] == 0 and r["menu"] == "direct"
    ]
    assert len(q) == 4
    for a in q:
        assert a["queue_pass"] == a["tolerance"]
        assert a["queue_s"] == 78
        if a["quality"] == "answers":
            assert a["competitor"] == "earlier" and a["other_s"] == 42
            assert not a["success"]
        else:
            assert a["competitor"] == "eight" and a["other_s"] == 162
            assert a["success"] == a["tolerance"]
    damaged = deepcopy(arrays)
    damaged["part1"][0, 0, 0, TAGS.index("buy8")] += 1
    with pytest.raises(ValueError):
        report(tables, damaged, draws=19)


def test_must_charge_outer_clock_index_and_all_physical_reads():
    tables, _ = fixture()
    subset = [
        list(filter(lambda x: x["panel"] == "part1" and x["rep"] == 1, tables[k]))
        for k in ("indices", "services", "waves")
    ]
    assert clocks("part1", 1, *subset)["queue"]["validation"] == 1
    for pos, key in ((0, "outer_setup"), (1, "total"), (1, "elapsed"), (2, "tokens"), (2, "count")):
        bad = deepcopy(subset)
        bad[pos][0][key] += 1
        with pytest.raises(ValueError):
            clocks("part1", 1, *bad)
