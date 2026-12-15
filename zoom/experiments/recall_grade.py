"""Grade the locked list policies, the best fixed competitors and three reference upper bounds."""

import numpy as np
import pandas as pd

from src.absence import measure
from src.absence_cap import BUDGETS
from src.absence_mixture import envelope
from src.data import RESULTS
from src.recall import METHODS, ideal, reached, take

from .absence_budget import STATIC, memory, summarize
from .absence_cap import ordering
from .absence_service import parts
from .common import write
from .recall_offer import Session

CHOOSE = ("original", "single", "newest_fixed", "history_fixed", "newest_tuned", "history_tuned")
FIXED = STATIC + [f"{k}_at{j}" for k in CHOOSE[1:] for j in (1, 2, 3)]
MAIN = "new_history_fixed_500"
CONTRASTS = ("old_original_500", "old_history_fixed_500", "mixture", "history_fixed_at3", "many")


def history(name, level, arrays, data, whole, length, gold, mode, budget):
    chosen = reached(arrays[name], level)
    entry = take(data, chosen)
    w = level * length
    details = []
    for group, mask in (
        ("all", np.ones(len(entry), bool)),
        ("one", gold == 1),
        ("multiple", gold > 1),
    ):
        tp, tn, p, a = map(int, entry[mask].sum(0))
        n = int(mask.sum())
        case = chosen[mask]
        prefix = (case + 1) // 2
        older = (prefix < level[mask]) & (case != 0)
        did_return = entry[mask, 2].astype(bool)
        q = (case % 2 == 0) & did_return
        used_set = q & np.array(
            [
                bool(c and c % 2 == 0 and whole.keys[i][c - 2] != whole.keys[i][c - 1])
                for i, c in zip(np.flatnonzero(mask), case, strict=True)
            ]
        )
        details.append(
            dict(
                schedule=mode,
                choice=name,
                budget=budget,
                group=group,
                n=n,
                **measure(tp, tn, p, a, n),
                cost=int(w[mask].sum()),
                history=int(older.sum()),
                sets=int(q.sum()),
                different=int(used_set.sum()),
                changed_correct=int((used_set & entry[mask, 0].astype(bool)).sum()),
            )
        )
    return entry, w, details


def calibrate(vectors, arrays, level, plan, budget):
    n = len(level)
    result = []
    for rule in ("history", "newest"):
        raw = reached(arrays[rule + "_offer"], level)
        prob = take(arrays[rule + "_prob"], level - 1)
        credit = take(vectors, raw)[:, 0]
        if not (prob.shape == credit.shape == (n,) and np.all(prob <= 1.0) and np.all(prob >= 0.0)):
            raise ValueError("Check forecasts")
        bins = np.minimum(9, np.floor(prob * 10).astype(int))
        for idx in range(10):
            use = bins == idx
            result.append(
                dict(
                    schedule=plan,
                    choice=rule,
                    budget=budget,
                    bin=idx,
                    n=int(use.sum()),
                    predicted=float(prob[use].sum()),
                    correct=int(credit[use].sum()),
                    squared=float(np.sum((prob[use] - credit[use]) ** 2)),
                )
            )
    return result


def oracle(data, length, order, budget, paths):
    results = []
    for name in ("any", "any_single", "old_latest", "old_history", "new_latest", "new_history"):
        hit = units = 0
        for i, j in parts(len(data)):
            use = order[i:j]
            idx = name.split("_")[0]
            earned, d = ideal(
                data[use],
                length[use],
                budget,
                observed=paths[idx][use] if idx in paths else None,
                newest=name.endswith("_latest"),
                single=name.endswith("_single"),
            )
            hit += int(earned.sum())
            units += int(length[use] @ d)
        p = int(data[:, 0, 3].sum())
        results.append(
            dict(
                budget=budget,
                name=name,
                correct=hit,
                positives=p,
                max_f1=2 * hit / (p + hit),
                cost=units,
                share=units / (3 * int(length.sum())),
            )
        )
    return results


def grade(fold):
    full = Session.open(fold, "test")
    data = full.outcomes()
    examples = full.panel.examples
    gold = np.array([len(row.answers) for row in examples])
    order = ordering(examples)
    state, role, tokens, _ = memory(fold, "flow")
    costs = {k: tokens * (1 + i // 2) for i, k in enumerate(STATIC)}
    with (
        np.load(RESULTS / f"recall_{fold}_menu.npz") as f,
        np.load(RESULTS / f"absence_{fold}_schedule_flow.npz") as old,
    ):
        arrays = dict(f)
        original = dict(old)
    np.testing.assert_array_equal(tokens, arrays["tokens"])
    np.testing.assert_array_equal(full.regular, arrays["original"])
    np.testing.assert_array_equal(full.single, arrays["single"])
    for j, k in enumerate(METHODS):
        np.testing.assert_array_equal(take(data, arrays["original"][:, j]), state[k])
    by_choice, reliability, bounds = [], [], []

    def store(tag, name, d, key, budget):
        out, bill, details = history(
            name, d, arrays, data, full.history[2], tokens, gold, key, budget
        )
        state[tag], costs[tag] = out, bill
        by_choice.extend([dict(fold=fold, method=tag, **item) for item in details])

    for j in range(1, 4):
        for name in CHOOSE[1:]:
            store(f"{name}_at{j}", name, np.full(len(data), j, "B"), "fixed", j)
    for budget in BUDGETS:
        paths = {"old": original[f"reserve_{budget}"], "new": arrays[f"new_{budget}"]}
        for k, d in paths.items():
            for name in CHOOSE:
                store(f"{k}_{name}_{budget}", name, d, k, budget)
            reliability.extend(
                [dict(fold=fold, **item) for item in calibrate(data, arrays, d, k, budget)]
            )
        bounds.extend(
            [dict(fold=fold, **item) for item in oracle(data, tokens, order, budget, paths)]
        )
    methods = list(state)
    summary = summarize([state[k] for k in methods], [costs[k] for k in methods], state["many"])
    rows = [
        dict(fold=fold, method=k, work=s["cost"] / costs["many"].sum(), **s)
        for k, s in zip(methods, summary, strict=True)
    ]
    names = FIXED + [MAIN, "old_original_500", "old_history_fixed_500"]
    population = np.stack([np.column_stack([state[k], costs[k]]) for k in names], axis=1)
    rates = {k: population[role == k].sum(0) for k in np.unique(role)}
    print("assembled", fold, len(data), len(state), flush=True)
    return rows, by_choice, reliability, bounds, rates


def estimates(counts):
    names = FIXED + [MAIN, "old_original_500", "old_history_fixed_500"]
    n = len(FIXED)
    values = 2 * counts[..., 0] / np.maximum(1, counts[..., 2] + counts[..., 3])
    output = {k: values[..., i].mean(1) for i, k in enumerate(names)}
    static = counts[..., :n, :]
    budget = counts[..., n, 4]
    line, left, right, ratio = envelope(
        static[..., 0], static[..., 2], static[..., 0, 3], static[..., 4], budget
    )
    output["mixture"] = line.mean(1)
    return output, (line, left, right, ratio)


def paired(groups, draws=5000, seed=17865):
    labels = sorted(set.union(*(set(table) for table in groups)))
    table = np.zeros((len(labels), len(groups), len(FIXED) + 3, 5))
    for j, d in enumerate(groups):
        for item, cell in d.items():
            table[labels.index(item), j] = cell
    start, details = estimates(table.sum(0)[None])
    line, left, right, portion = details
    mix = [
        dict(
            fold=i,
            first=FIXED[left[0, i]],
            second=FIXED[right[0, i]],
            second_fraction=portion[0, i],
            f1=line[0, i],
        )
        for i in range(len(groups))
    ]
    rng = np.random.default_rng(seed)
    packed = table.reshape(len(labels), -1)
    stats = []
    for j in range(0, draws, 250):
        w = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), min(250, draws - j))
        tall = (w @ packed).reshape(len(w), *table.shape[1:])
        if (tall[:, :, 0, 4] <= 0).any():
            raise ArithmeticError("Empty fold")
        stats.append(estimates(tall)[0])
    rows = []
    for k in CONTRASTS:
        changes = np.concatenate([t[MAIN] - t[k] for t in stats])
        a = 0.025 / len(CONTRASTS)
        lo, hi, b, c = np.quantile(changes, [0.025, 0.975, a, 1 - a])
        rows.append(
            dict(
                method=MAIN,
                reference=k,
                score=start[MAIN][0],
                base=start[k][0],
                difference=(start[MAIN] - start[k])[0],
                low=lo,
                high=hi,
                adjusted_low=b,
                adjusted_high=c,
                seed=seed,
                draws=draws,
                roles=len(labels),
            )
        )
    return rows, mix


def collect():
    records = [grade(i) for i in range(10)]
    for j, tag in enumerate(["grade", "choice", "reliability", "oracle"]):
        a = pd.DataFrame([row for sub in records for row in sub[j]])
        a.to_csv(RESULTS / f"recall_{tag}.csv", index=False)
        if j == 0:
            agg = {k: "sum" for k in a if k not in ("fold", "method")}
            agg.update({k: "mean" for k in ("f1", "em", "tnr", "precision", "recall")})
            t = a.groupby("method").agg(agg)
            t["work"] = t.cost / t.loc["many", "cost"]
            t.to_csv(RESULTS / "recall_macro.csv")
        if j == 1:
            agg = {
                k: "sum"
                for k in a
                if k not in ("fold", "method", "schedule", "choice", "budget", "group")
            }
            agg.update({k: "mean" for k in ("f1", "em", "tnr", "precision", "recall")})
            a.groupby(["method", "group"]).agg(agg).to_csv(RESULTS / "recall_cases.csv")
    effects, mixture = paired([row[-1] for row in records])
    write("recall_effects", effects)
    write("recall_front", mixture)
    for row in effects:
        print(row, flush=True)


if __name__ == "__main__":
    collect()
