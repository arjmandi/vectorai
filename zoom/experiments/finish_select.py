"""Choose an additive and a rooted reader independently on the eight development titles."""

import json
import sys
from time import perf_counter as clock

import pandas as pd

from src.data import OUT
from src.finish_excerpts import Witness
from src.turns import unfold

from .common import write
from .finish_fit import NAMES
from .finish_pages import Edition
from .hop_data import titles
from .turn_inputs import answers
from .volume_data import gold

WINNERS = OUT / "finish-plans.json"
ALPHAS = (0.05, 0.2, 0.5, 1.0, 3.0)
TEMPS = (0.65, 0.8, 1.0, 1.25, 1.6, 2.0)
STEPS = 16
TOL = 0.005
FIELDS = ("kind", "whole", "objective_type", "temp", "alpha")


def grid(choice=None):
    if choice is None:
        for name in NAMES:
            for bonus in (0.0, 0.1, 0.25, 0.5):
                for obj in ("field", "linear"):
                    yield dict(kind=name, whole=bonus, objective_type=obj, temp=1.0, alpha=0.5)
    else:
        for obj in ("field", "linear"):
            for temp in TEMPS:
                for a in ALPHAS if obj == "field" else (0.5,):
                    yield {**choice[obj], "temp": temp, "alpha": a}


def targets(x, y, i, refs):
    q = x["questions"][i]
    answer = refs[q]
    sites = [y["aligned"][k] for k in y["target"][i]]
    return q, answer, sites


def development(b):
    if b.j not in titles("val"):
        raise ValueError("This tuning stage requires a development work")
    for i, groups in enumerate(unfold(b.ids, b.masks)):
        seen = ()
        levels = []
        for v in groups:
            seen += tuple(sorted(v))
            levels.append(seen)
        yield i, tuple(levels)


def objective(b, i, positions, plan):
    f = b.objective(i, positions, plan["temp"], plan["alpha"])
    if plan["objective_type"] == "field":
        return f
    if plan["objective_type"] != "linear":
        raise ValueError("Unknown coverage objective")
    return f.direct()


def pair(p, f, plan, offer=None):
    old = None
    for limit in (256, 512):
        menu = (
            offer
            if limit == 256 and offer is not None
            else p.menu(plan["kind"], plan["whole"], old, budget=limit)
        )
        t = menu.optimize(f, limit, STEPS, TOL)
        flags = t.reading()
        words = p.verify(flags, limit, old)
        assert words == t.stats[-1, 4]
        yield flags, dict(words=words, solves=len(t.stats), gap=t.stats[-1, 2] - t.stats[-1, 1])
        old = flags


def one(b, i, levels, p, q, a, sites, plans):
    witness = Witness(p, b.x["docs"], q, a, sites)
    loc = b.positions(i, p.keys)
    menus = {}
    issued = {}
    result = []
    for ix, plan in enumerate(plans):
        f = objective(b, i, loc, plan)
        order = (plan["kind"], plan["whole"])
        if order not in menus:
            menus[order] = p.menu(*order, budget=256)
        small = menus[order]
        t = small.optimize(f, 256, STEPS, TOL)
        first = t.reading()
        key = (order, p.layout(first).tobytes())
        if key not in issued:
            issued[key] = p.menu(*order, previous=first, budget=512)
        u = issued[key].optimize(f, 512, STEPS, TOL)
        second = u.reading()
        for limit, tr, row, prev in ((256, t, first, None), (512, u, second, first)):
            words = p.verify(row, limit, prev)
            expected = tr.stats[-1]
            assert words == expected[4]
            result.append(
                dict(
                    candidate=ix,
                    cap=limit,
                    words=words,
                    steps=len(tr.stats),
                    gap=expected[2] - expected[1],
                    **witness.evaluate(row),
                )
            )
    for k in range(2):
        flags = p.entire(k)
        result.append(
            dict(
                candidate=-1,
                cap=256 * (k + 1),
                words=p.verify(flags, 256 * (k + 1)),
                steps=0,
                gap=0.0,
                **witness.evaluate(flags),
            )
        )
    return result


def choose(tag, plans, refs, smoke=False):
    output = []
    for j in titles("val")[:1] if smoke else titles("val"):
        start = clock()
        b = Edition(j)
        y = gold(j)
        rows = []
        n = 0
        for i, levels in development(b):
            q, a, sites = targets(b.x, y, i, refs)
            if not (a and a.strip() and all(sites)):
                continue
            p = b.prepare(i, levels)
            rows.extend(one(b, i, levels, p, q, a, sites, plans))
            n += 1
            if smoke and n == 5:
                break
        t = pd.DataFrame(rows)
        tab = t.groupby(["candidate", "cap"], as_index=False).mean()
        assert len(t) == len(tab) * n
        for v in tab.to_dict("records"):
            output.append(dict(book=j, n=n, **v))
        print(tag, j, n, len(rows), round(clock() - start, 3), flush=True)
    s = pd.DataFrame(output)
    result = s.drop(columns=["book", "n", "cap"]).groupby("candidate").mean().reset_index()
    result["n"] = s[s["candidate"] == 0]["n"].sum() // 2
    table = pd.DataFrame(plans).reset_index(names="candidate")
    final = table.merge(result, on="candidate", how="outer").sort_values("candidate")
    if not smoke:
        write("finish_select_" + tag + "_books", output)
        write("finish_select_" + tag, final.to_dict("records"))
    chosen = {}
    for obj in ("field", "linear"):
        ok = final[(final.objective_type == obj) & (final.kind != "permuted")]
        best = ok.iloc[ok.objective.to_numpy().argmax()]
        chosen[obj] = {k: best[k] for k in FIELDS}
        print(obj, chosen[obj], best.objective, best.credit, best.complete, flush=True)
    return chosen


def run(smoke):
    refs = answers()
    base = choose("attention", list(grid()), refs, smoke)
    best = choose("weights", list(grid(base)), refs, smoke)
    if not smoke:
        WINNERS.write_text(json.dumps(best, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] not in (["smoke"], ["val"]):
        raise ValueError("Choose smoke or val")
    run(sys.argv[1] == "smoke")
