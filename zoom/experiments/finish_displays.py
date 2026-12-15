"""Grade the exact source addresses only after the presentation decisions are frozen."""

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from src.data import RESULTS, key
from src.finish_contract import ALL, CAP, INTACT, build
from src.finish_excerpts import Witness, sort_by_score
from src.finish_proof import read
from src.turn_brief import ceilings

from .common import tokens, write
from .finish_generate import check, queue
from .finish_issue import plan, planner, released
from .finish_lean_run import address
from .finish_pages import Edition
from .finish_proof import filename
from .finish_read import TEST
from .finish_roster import frame, names
from .finish_select import STEPS, TOL, WINNERS, objective, targets
from .turn_inputs import answers
from .volume_data import gold

ITERATIONS = (1, 2, 4, 8, 16, 32, 64)


def bitmap(p, v):
    return hashlib.sha256(p.layout(v).tobytes()).hexdigest()


def source_limits(p, flags, r):
    # Every omission cuts the possible continuous span. Never create an answer across a gap.
    vals = (
        ceilings([tokens(a) for a in p.plaintext(flags)], r)
        if r
        else dict(exact=np.nan, span=np.nan, bag=np.nan, coverage=np.nan)
    )
    return dict(
        span_exact=vals["exact"],
        best_span=vals["span"],
        best_bag=vals["bag"],
        coverage=vals["coverage"],
    )


def compact(p, flags, c, f, size):
    """Refine the numerical effort, retaining the best feasible choice through that step."""
    trace = c.optimize(f, size, max(ITERATIONS), 0.0)
    previous = None
    for target in ITERATIONS:
        step = min(target, len(trace.stats)) - 1
        used = trace.reading(step)
        d = bitmap(p, used)
        xy = trace.stats[step]
        if p.verify(used, size, flags) != xy[4]:
            raise ArithmeticError("Wrong length in numerical refinement")
        yield (
            used,
            dict(
                steps=target,
                actual=step + 1,
                lower=xy[1],
                upper=xy[2],
                full=xy[3],
                relative=(xy[2] - xy[1]) / max(1.0e-20, xy[3]),
                display=d,
                changed=int(previous is not None and d != previous),
                final=int(d == bitmap(p, trace.reading())),
                words=xy[4],
            ),
        )
        previous = d


def second_stage(b, i, p, initial, lean, tree, config):
    pos = b.positions(i, p.keys)
    base = config["field"]
    f = objective(b, i, pos, base)
    extra = config["linear"]
    g = objective(b, i, pos, extra)
    a = p.menu(base["kind"], base["whole"], initial["field"], budget=512)
    d = p.menu(extra["kind"], extra["whole"], initial["linear"], budget=512)
    m = p.menu(base["kind"], base["whole"], initial["match"], budget=512)
    z = released(lean, b, i, p)
    second = {
        "field": a.optimize(f, 512, STEPS, TOL).reading(),
        "optimal": plan(tree, f, a, 512),
        "match": m.optimize(f.direct(), 512, STEPS, TOL).reading(),
        "linear": d.optimize(g, 512, STEPS, TOL).reading(),
        "rank": sort_by_score(p, z[:, 1] - z[:, 0], 512),
    }
    for k, view in second.items():
        required = None if k == "rank" else initial["field" if k == "optimal" else k]
        p.verify(view, 512, required)
        p.verify(initial["long"], 1536, view)
    small = p.menu(base["kind"], base["whole"], budget=256)
    traces = {
        256: compact(p, None, small, f, 256),
        512: compact(p, initial["field"], a, f, 512),
    }
    return second, traces


def examine(j, stage, config, refs, inventory, meta, tree):
    b = Edition(j, device=stage == "test")
    y = gold(j)
    with np.load(address(j)) as lean:
        for (i, levels), row in zip(b.requests, frame(j).itertuples(index=False), strict=True):
            item = j * 100000 + i
            q, answer, sites = targets(b.x, y, i, refs)
            if not (
                item == row.item
                and key(q) == row.question
                and answer.strip()
                and all(len(s) for s in sites)
                and len(sites) == row.hop
            ):
                raise ValueError("Answer or source addresses changed")
            p, flags, _ = planner(b, i, levels, lean, tree[item, 256], config)
            w = Witness(p, b.x["docs"], q, answer, sites)
            common = dict(book=j, index=i, item=item, hop=row.hop, rank=row.rank)
            ref = tokens(answer)
            primary, zoom, refinement = [], [], []
            for role in ALL:
                m = meta[item, role]
                v = flags[role]
                _, digest = build(inventory[j], q, p.emit(v))
                display = bitmap(p, v)
                if (
                    display != m.display
                    or digest != m.fingerprint
                    or p.verify(v, CAP[role]) != m.words
                ):
                    raise ValueError("The reconstructed words differ from what the model saw")
                marks = w.evaluate(v)
                if role in INTACT:
                    if marks["complete"] != marks["any_all"] or marks["cut"]:
                        raise ValueError("Whole-paragraph fraction mismatch")
                primary.append(
                    dict(
                        **common,
                        role=role,
                        display=display,
                        words=m.words,
                        cap=CAP[role],
                        ref_words=len(answer.split()),
                        ref_tokens=len(ref),
                        **marks,
                        **source_limits(p, v, ref),
                    )
                )
            second, traces = second_stage(b, i, p, flags, lean, tree[item, 512], config)
            for role, v in second.items():
                zoom.append(
                    dict(
                        **common,
                        role=role,
                        display=bitmap(p, v),
                        words=p.verify(v, 512),
                        contains=int(np.all(p.layout(v)[p.layout(flags[role])])),
                        **w.evaluate(v),
                    )
                )
            for size, by in traces.items():
                actual = flags if size == 256 else second
                for v, record in by:
                    refinement.append(
                        dict(
                            **common,
                            cap=size,
                            **record,
                            deployed=int(record["display"] == bitmap(p, actual["field"])),
                            verified=int(record["display"] == bitmap(p, actual["optimal"])),
                            **w.evaluate(v),
                        )
                    )
            yield primary, zoom, refinement


def evaluate(stage):
    if stage not in ("pilot", "test"):
        raise ValueError("Choose pilot or test")
    if stage == "test":
        for task in queue(stage, "base"):
            check(task)
    cfg = json.loads(WINNERS.read_bytes())
    proof = {(d["item"], d["cap"]): d for d in read(filename(stage))}
    source = "finish_" + stage
    raw = pd.read_csv(RESULTS / f"{source}_inputs.csv")
    meta = {(x.item, x.role): x for x in raw.itertuples(index=False)}
    refs = answers()
    names_ = names()
    grades, levels, steps = [], [], []
    for j in TEST if stage == "test" else [16]:
        for first, mid, refined in examine(j, stage, cfg, refs, names_, meta, proof):
            grades.extend(first)
            levels.extend(mid)
            steps.extend(refined)
        print(j, len(grades), len(levels), len(steps), flush=True)
    n = 1366 if stage == "test" else 8
    if len(grades) != n * len(ALL) or len(levels) != 5 * n or len(steps) != 2 * len(ITERATIONS) * n:
        raise ValueError("Missing comparisons")
    for title, rows, columns in (
        ("screens", grades, ["role"]),
        ("expanded", levels, ["role"]),
        ("resolution", steps, ["cap", "steps"]),
    ):
        write(source + "_" + title + "_items", rows)
        t = pd.DataFrame(rows)
        tab = (
            t.drop(columns=["book", "item", "index", "rank", "hop"])
            .groupby(columns, as_index=False)
            .mean(numeric_only=True)
        )
        tab["n"] = n
        write(source + "_" + title, tab.to_dict("records"))
        print(
            tab[columns + ["words", "credit", "any_all", "complete"]]
            .round(4)
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
