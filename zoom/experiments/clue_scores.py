"""Choose on earlier books, then retain matched controls and all exact question traces."""

import json
import sys
from itertools import product
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.clue_reader import CONFIGS, CONTROL, ROLES, SUITES, Question, features, parts, signal
from src.clue_text import query
from src.coincident_reader import Panel
from src.library_direct import Scalar
from src.library_search import order, take

from .clue_data import HOME, SAVE, WIDTHS, table
from .clue_fit import books, read
from .coincidence_fit import assets
from .coincidence_scores import HOME as BASE
from .coincidence_scores import evaluation_inputs, slices
from .common import write
from .library_report import Evaluation
from .volume_data import titles

DEPTHS = (128, 256, 512)
POLICY = SAVE / "policy.json"
MATCH = (
    "plain_direct_512",
    "combined_pairs_512",
    "combined_direct_512",
    "together_direct_512",
    "together_distance_512",
    "together_subsets_512",
)


def label(key, depth):
    return key + "_" + str(depth)


def select(rows):
    frame = pd.DataFrame(rows)
    use = frame[(frame.group == "primary") & frame["view"].isin(["at8", "at32"])]
    data = []
    for key, level in product(CONFIGS, DEPTHS):
        group, role = parts(key)
        name = label(key, level)
        x = use[use.model == name]
        assert len(x) == 2
        data.append(
            dict(
                model=key,
                group=group,
                role=role,
                level=level,
                tag=name,
                utility=x.complete.mean() + 0.5 * x.coverage.mean(),
            )
        )

    def pick(group):
        chosen = max(
            (r for r in group if r["level"] == 512),
            key=lambda r: (r["utility"], -ROLES.index(r["role"])),
        )
        short = next(
            r
            for r in group
            if r["model"] == chosen["model"] and r["utility"] >= chosen["utility"] - 0.0025 - 1e-12
        )
        return dict(full=chosen["tag"], short=short["tag"])

    p = {}
    for prefix, context in (("static", False), ("context", True)):
        x = [r for r in data if (r["group"] == "plus") == context]
        p[prefix] = pick(x)
        p[prefix + "_fixed"] = pick([r for r in x if r["role"] in CONTROL])
        p[prefix + "_field"] = pick([r for r in x if r["role"] not in CONTROL])
        p[prefix + "_joint"] = pick([r for r in x if r["role"] == "joint"])
    write("clue_choice", data)
    POLICY.write_text(json.dumps(p, indent=2) + "\n")
    print(p, flush=True)
    return p


def suite(plan):
    keys = {u for v in plan.values() for u in v.values()}
    for key in ("static_field", "static_joint", "context_field", "static"):
        group = plan[key]["full"].split("_")[0]
        keys.update(label(group + "_" + r, 512) for r in ROLES)
    return sorted(keys)


def probes(part):
    size, p, ask, v = evaluation_inputs(part)
    t = table()
    for d in WIDTHS:
        v["table" + str(d)], v["local"] = query(t, ask, d, True)
    return size, p, ask, v


def rankings(part, pool):
    size, p, ask, v = probes(part)
    bks = titles(part.split("_")[0])
    offset, active, logp = slices(p, size)
    keys = sorted({k.rsplit("_", 1)[0] for k in pool})
    models = {k: read(k) for k in keys}
    levels = {k: [d for d in DEPTHS if label(k, d) in pool] for k in keys}
    values = {k: np.full((*p.shape, 32), -np.inf) for k in pool}
    addresses = {k: np.zeros((*p.shape, 32), "i") for k in pool}
    bills = []
    for j, b in enumerate(bks):
        owners = np.flatnonzero(active[:, j])
        t0 = clock()
        host = assets(b)
        w, atom = books(b)
        t1 = clock()
        for lo in range(0, len(owners), 32):
            rows = owners[lo : lo + 32]
            qs = [ask[i] for i in rows]
            q = {k: v[k][rows] for k in ("sse", "gloss", "raw", "table256", "table1024", "local")}
            x = Question(host.request(qs, q), w)
            for family in SUITES:
                relevant = [k for k in keys if parts(k)[0] == family]
                if not relevant:
                    continue
                panel = x.panel(family)
                peak = signal(atom, q["local"], panel.ids)
                for k in relevant:
                    z = features(panel, parts(k)[1], peak)
                    score = Panel(panel.ids, z, None).rank("direct", models[k])
                    for d in levels[k]:
                        title = label(k, d)
                        rank = order(score[:, :d], 32)
                        values[title][rows, j] = (
                            Scalar(1.0, 0.0).mapping(take(score, rank)) + logp[rows, j, None]
                        )
                        addresses[title][rows, j] = take(panel.ids, rank) + offset[j]
        bills.append(dict(book=b, n=len(owners), load=t1 - t0, calc=clock() - t1))
        print(b, len(owners), round(clock() - t1, 3), flush=True)
    write("clue_score_" + part, bills)
    out = {}
    for title in pool:
        a = values[title].reshape(len(p), -1)
        ix = order(a, 32)
        assert np.isfinite(take(a, ix)).all()
        out[title] = take(addresses[title].reshape(len(p), -1), ix)
    return out


def evaluate(part):
    val = part == "val"
    plan = {} if val else json.loads(POLICY.read_bytes())
    pool = (
        [label(k, d) for k, d in product(CONFIGS, DEPTHS)]
        if val
        else sorted(set(suite(plan)) | {label(k, 512) for k in CONFIGS})
    )
    answers = rankings(part, pool)
    np.savez_compressed(HOME / f"answers-{part}.npz", **answers)
    a = Evaluation(part.split("_")[0])
    with np.load(BASE / f"answers-{part}.npz") as r:
        for k in MATCH:
            answers[k] = r[k]
    for k, x in answers.items():
        a.evaluate(k, {i: x[:, :i] for i in (1, 8, 32)})
    if val:
        plan = select(a.rows)
    main = plan["static"]["full"]
    extra = tuple(
        k for k in dict.fromkeys(u for p in plan.values() for u in p.values()) if k != main
    )
    a.finish("clue_" + part, main, extra=extra)
    exact = plan["static_joint"]["full"]
    if exact != main:
        a.finish("clue_matched_" + part, exact)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test", "test_masked")
        evaluate(job)
