"""Separate learned semantic retrieval, direct fusion, and novel-specific coverage forecasts."""

import json
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.annotation import learn_inputs
from src.contexts import deposit, diverse, interpolate, normal
from src.data import CACHE, OUT, RESULTS

from .common import bootstrap, write
from .relic_data import books
from .relic_eval import evaluate, loaded

HOME = CACHE / "novel_encoding"
BUDGETS = [1, 3, 5, 8, 16, 24, 32]
PLAN = OUT / "annotation.json"


def forecast(split):
    p, lex = loaded(split)
    output = RESULTS / f"annotation_{split}.npz"
    nets = [
        CatBoostClassifier().load_model(str(OUT / f"annotation-{q}.cbm"))
        for q in ["cover", "center"]
    ]
    result = {}
    times = []

    def record(name, idx, z):
        if name not in result:
            result[name] = np.zeros((len(p.rows), z.shape[1]), z.dtype)
        result[name][idx] = z

    for book in np.unique(p.group):
        slots = np.flatnonzero(p.group == book)
        with np.load(HOME / f"{split}_{book}.npz") as f:
            assert np.array_equal(f["rows"], p.rows[slots])
            pos = f["start"] + 2
            q = f["query"].astype("f")
            d = f["doc"].astype("f")
        with np.load(CACHE / f"adapt_scores_{split}_{book}.npz") as f:
            assert np.array_equal(f["rows"], p.rows[slots])
            adapt, basic = f["adapt"], f["basic"]
            setup, read = f["times"]
        t0 = time.perf_counter()
        n = int(p.n[slots[0]])
        assert pos[-1] == n - 3
        for start in range(0, len(slots), 48):
            take = slice(start, start + 48)
            ids = slots[take]
            raw = q[take] @ d.T
            s = np.stack([lex[k][ids] for k in ("cover", "center")], axis=2)
            loc, x, _ = learn_inputs(p.ids[ids], s, n, pos, raw)
            record("loc", ids, loc)
            for tag, m in zip(["cover", "center"], nets, strict=True):
                value = m.predict(
                    x.reshape(-1, x.shape[2]), prediction_type="RawFormulaVal", thread_count=1
                ).reshape(loc.shape)
                record(tag, ids, value)
            hints = deposit(p.ids[ids], s[:, :, 0] + 0.25 * s[:, :, 1], n)
            for tag, value in [("adapt", adapt[take]), ("basic", basic[take])]:
                valid, fine = interpolate(pos, value)
                z = normal(fine)
                record(tag + "_loc", ids, z[np.arange(len(ids))[:, None], loc - 2])
                for mix in [0.0, 1.0, 2.0, 4.0]:
                    record(f"{tag}{mix:g}", ids, diverse(valid, z + mix * hints, 80, 2))
        times.append(
            dict(
                book=book,
                n=len(slots),
                setup_s=setup,
                read_s=read,
                joint_s=time.perf_counter() - t0,
            )
        )
        print(book, len(slots), round(times[-1]["joint_s"], 2), flush=True)
    np.savez_compressed(output, rows=p.rows, **result)
    write(f"annotation_{split}_time", times)


def rankings(data, depth=32):
    loc = data["loc"]
    saved = {}
    for c in [0.0, 0.25, 0.5, 1.0]:
        score = data["cover"] + c * data["center"]
        for a in [0.0, 0.25, 0.5, 1.0, 2.0]:
            val = score + a * data["adapt_loc"]
            saved[f"stack_{c:g}_{a:g}"] = diverse(loc, val, depth, 2)
    for k in data:
        if k.startswith(("adapt", "basic")) and not k.endswith("loc"):
            saved[k] = data[k][:, :depth]
    return saved


def evaluate_set(split):
    p, _ = loaded(split)
    table = []
    with np.load(RESULTS / f"annotation_{split}.npz") as f:
        assert np.array_equal(p.rows, f["rows"])
        choices = rankings(dict(f))
        pool = f["loc"]
        upper = p.outcome(pool, 5)[0].any(1)
    with np.load(RESULTS / f"literary_{split}.npz") as f:
        for name in ["lexical", "direct_spread", "direct_mix4", "reversed_mix4"]:
            choices[name] = f[name]
    values = {
        k: np.maximum.accumulate(p.outcome(z, 5)[0], axis=1).astype(float)
        for k, z in choices.items()
    }
    for key, v in values.items():
        table.extend(
            [
                dict(method=key, depth=k, n=len(v), covered=v[:, k - 1].mean(), pool96=upper.mean())
                for k in BUDGETS
            ]
        )
    plan = {}
    if split == "val":
        for tag, test in [
            ("stack", lambda x: x.startswith("stack_")),
            ("adapt", lambda x: x.startswith("adapt")),
            ("direct", lambda x: x.startswith("basic")),
            ("unadapted", lambda x: x.startswith("stack_") and x.endswith("_0")),
        ]:
            selected = {}
            for k in [*BUDGETS, 0]:

                def objective(x, k=k):
                    if k:
                        return (values[x][:, k - 1].mean(), values[x][:, :k].mean())
                    return (values[x][:, [0, 7, 31]].mean(), values[x][:, :32].mean())

                selected[str(k)] = max(filter(test, values), key=objective)
            plan[tag] = selected
        PLAN.write_text(json.dumps(plan, indent=2) + "\n")
    plan = json.loads(PLAN.read_text())
    pairs = []
    for k in BUDGETS:
        primary = plan["stack"][str(k)]
        for tag, pick in [
            ("stack", primary),
            ("adapt", plan["adapt"][str(k)]),
            ("pooled", plan["stack"]["0"]),
        ]:
            for ref in list(
                dict.fromkeys(
                    [
                        "lexical",
                        "direct_mix4",
                        plan["direct"][str(k)],
                        plan["unadapted"][str(k)],
                        plan["adapt"][str(k)],
                    ]
                )
            ):
                delta = values[pick][:, k - 1] - values[ref][:, k - 1]
                d, lo, hi = bootstrap(delta, p.group)
                pairs.append(
                    dict(
                        group=tag,
                        method=pick,
                        depth=k,
                        control=ref,
                        n=len(p.rows),
                        full=values[pick][:, k - 1].mean(),
                        delta=d,
                        lo=lo,
                        hi=hi,
                    )
                )
        print(
            k, primary, round(values[primary][:, k - 1].mean(), 4), "pool", upper.mean(), flush=True
        )
    write(f"annotation_{split}_all", table)
    write(f"annotation_{split}_diff", pairs)
    if split == "test":
        novels = books()
        rows = []
        for key in list(
            dict.fromkeys(
                [plan[tag][k] for tag in plan for k in ["1", "0"]]
                + ["lexical", "direct_mix4", "adapt0", "basic0"]
            )
        ):
            score, _, _ = evaluate(p, novels, choices[key][:, 0], 5)
            rows.append(dict(method=key, **{k: v.mean() for k, v in score.items()}))
        write("annotation_test_quote", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("val", "test")
        forecast(job)
        evaluate_set(job)
