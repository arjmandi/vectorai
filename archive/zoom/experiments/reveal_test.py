"""Change predicted meaning over the slider. Evaluate all levels and irreversible constraints."""

import argparse
import json
import time
from dataclasses import asdict
from itertools import product

import numpy as np

from src.reveal import Session
from src.reveal_view import Plan, direct, display, greedy
from src.scope import Scope

from .common import write
from .session_data import CHOICE, panel, references, scores, summarize, weights


def select():
    sources = panel("dev")
    estimates = weights("dev")
    valid = np.array([list(map(bool, row.targets)) for row in sources])
    best = -np.inf
    configs = list(
        product((10.0, 18.0, 30.0), (60.0, 100.0, 156.0), (0.5, 1.5, 3.0, 6.0), (0.25, 1.0, 4.0))
    )
    stats = []
    start = time.perf_counter()
    for c in configs:
        params = Plan(*c)
        y = np.zeros((len(sources), 1, 2))
        words = np.zeros_like(y)
        for i, (doc, z) in enumerate(zip(sources, estimates, strict=True)):
            if not valid[i].any():
                continue
            s, _ = params.build(doc.rule, *z)
            r = s.solve()
            v = display(r)
            assert not doc.rule.omitted(v[0]) and not doc.rule.omitted(v[1])
            for j in (0, 1):
                y[i, 0, j] = doc.evaluate(v[j], j)
                words[i, 0, j] = len(v[j])
        summary = {
            target: scores(valid, y, target)[0] for target in ("tiny", "short", "equal", "paired")
        }
        stats.append(
            dict(
                **asdict(params),
                **summary,
                small=scores(valid, words, "tiny")[0],
                large=scores(valid, words, "short")[0],
                elapsed=time.perf_counter() - start,
            )
        )
        if summary["equal"] > best:
            champion = params
            best = summary["equal"]
            print(len(stats), stats[-1], flush=True)
    write("reveal_grid", stats)
    CHOICE.write_text(json.dumps(asdict(champion), indent=2) + "\n")


def evaluate(part, model="graph"):
    sources = panel(part)
    pred = weights(part, model)
    active = Plan(**json.loads(CHOICE.read_text()))
    views = references(part)
    records = []
    for i, (doc, z) in enumerate(zip(sources, pred, strict=True)):
        s, p = active.build(doc.rule, *z)
        continuous = s.solve()
        free = s.free()
        static = active.build(doc.rule, *z, static=True)[0].solve()
        early = greedy(s)
        a, b = direct(s, False)
        raw = display(continuous, False)
        unbound = Session(s.knots, s.site, s.pair)
        unconstrained = unbound.solve()
        mask = np.zeros(len(doc.words) - 1, bool)
        plain = Scope(mask, mask)
        loose = active.build(plain, *z)[0].solve()
        lower = s.grid(s.refine(1))
        check = s.value(continuous.release)
        assert abs(check - continuous.utility) < 1e-7 * max(1.0, abs(check))
        if (
            min(
                free - check,
                unconstrained.utility - check,
                check - s.value(static.release),
                check - early.utility,
                check - lower.utility,
            )
            < -1e-7
        ):
            raise ArithmeticError("Inconsistent exact or feasible objective")
        row = views[i]
        row.update(
            continuous=display(continuous),
            no_cap=raw,
            single=display(static),
            greedy=display(early),
            no_cues=display(loose),
            knots=display(lower),
            grid8=display(s.grid(s.refine(8))),
            independent_open=[np.flatnonzero(a), np.flatnonzero(b)],
        )
        for k in ("continuous", "single", "greedy", "knots", "grid8"):
            x, y = row[k]
            assert len(x) <= 48 and len(y) <= 144 and set(x) <= set(y)
            assert not doc.rule.omitted(x) and not doc.rule.omitted(y)
        records.append(
            dict(
                row=i,
                words=len(doc.words),
                early_price=p[0],
                late_price=p[1],
                early=len(raw[0]),
                late=len(raw[1]),
                early_clipped=len(raw[0]) > 48,
                late_clipped=len(raw[1]) > 144,
                early_visible=len(row["continuous"][0]),
                late_visible=len(row["continuous"][1]),
                independent_lost=int((a & ~b).sum()),
                independent=free,
                continuous=continuous.utility,
                greedy=early.utility,
                single=s.value(static.release),
                unbound=unconstrained.utility,
                knots=lower.utility,
                gap=(free - continuous.utility),
                cue_cost=(unconstrained.utility - check),
                events=len(np.unique(continuous.release)),
                segments=continuous.segments,
                cells=continuous.cells,
                peak=continuous.peak,
                residual=abs(check - continuous.utility),
            )
        )
    tag = f"reveal_{model}_{part}"
    write(tag + "_audit", records)
    summarize(
        tag,
        part,
        sources,
        views,
        "continuous",
        comparators=["continuous", "released", "graph_all2", "graph_strict"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", choices=("select", "dev", "test"))
    p.add_argument("--model", default="graph")
    opt = p.parse_args()
    for job in opt.jobs:
        if job == "select":
            select()
        else:
            evaluate(job, opt.model)
