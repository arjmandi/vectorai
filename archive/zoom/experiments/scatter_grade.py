"""Score decisions only after all panels, purchases and displays have been sealed."""

from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.influence_grade import diagnostics, grade
from src.role_eval import ceiling, compare, measures
from src.role_grade import PRIMARY
from src.role_policy import CAPS
from src.scatter_fit import Ledger
from src.scatter_grade import cross, envelope, pairs, purchases
from src.scatter_policy import BLOCK, continuous, prefix
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_eval import read_all
from .influence_test import choices
from .race_panel import display
from .role_eval import anchors
from .role_panel import get, labels
from .scatter_fit import restore
from .scatter_panel import file, panels, table
from .scatter_test import jobs, options, rebuild


def decisions(b, rows, tasks, n):
    (r,) = (v for v in rows if int(v["book"]) == b)
    f = file(b)
    if digest(f) != r["sha256"] or int(r["n"]) != n or int(r["policies"]) != len(tasks):
        raise ValueError("Decisions changed")
    with np.load(f, allow_pickle=False) as t:
        expect = {k + "_" + mode for k, *_ in tasks for mode in ("paid", "single", "nested")}
        if set(t) != (expect | {"wave"}):
            raise ValueError("Check panels")
        return {key: np.unpackbits(t[key], axis=-1).astype(bool) for key in t}


def historical(meta, words):
    verify("INFLUENCE-RESULTS.sha256")
    files = read_all(choices())
    try:
        by_work = {}
        success = {}
        for name in ("local_64", "local_96", "paid_64", "paid_96"):
            masks = np.vstack(
                [np.unpackbits(t[name + "_single"], axis=-1).astype(bool) for t in files]
            )
            results = grade(masks, words, meta.hits, meta.count, "single")
            vals = {k: v[:, 0] for k, v in results.items()}
            key = "previous_" + name
            success[key] = vals["complete"]
            sub = meta.populations()["primary"]
            _, by_work[key] = measures(meta.title, sub, vals)
        by_work.update({"fixed96": anchors()["fixed96"]})
        return by_work, success
    finally:
        for t in files:
            t.close()


def check_wave(s, price, before, full):
    fixed = prefix(s, 8)
    if (fixed & before).any() or (before & ~full).any():
        raise ValueError("Invalid first wave")
    opt = prefix(s, 64) & ~fixed
    ix = np.arange(0, len(s), BLOCK)
    allowed = np.add.reduceat((price * opt).sum(1), ix) // 2
    actual = np.add.reduceat((price * before).sum(1), ix)
    if (actual > allowed).any():
        raise ValueError("First wave costs too much")


def evaluated_book(data, z, price, models, rules, views, tasks):
    s, words = data[PRIMARY], data["words"]
    check_wave(s, price, views["wave"], views["update_64_paid"])
    scores = {name: np.zeros_like(s, "d") for name, *_ in tasks}
    for start in range(0, len(s), BLOCK):
        j = slice(start, start + BLOCK)
        data0 = {k: v[j] for k, v in data.items()}
        x, dist = rebuild(data0, price[j], z[j], models, rules["bins"])
        for name, k, _, _ in tasks:
            m = views[name + "_paid"][j]
            book = Ledger(z[j])
            y = book.pay(m)
            if k == "continuous":
                a = continuous(x, m, y, models[1][k], rules[k], s[j])
            else:
                a = dist.logits(m, y)
            scores[name][j] = a
    for name, k, method, depth in tasks:
        review = views[name + "_paid"]
        bill = purchases(s, review, price, depth, method)
        if method != "prefix" and np.any(review & ~prefix(s, 8) & (words > 1024)):
            raise ValueError("Unusable purchase")
        for mode in ("single", "nested"):
            mask = views[name + "_" + mode]
            np.testing.assert_array_equal(
                display(rules[k].menu(scores[name], words), words, mode), mask
            )
        yield name, review, scores[name], bill


def summarize(data, meta, rules, chosen):
    rows = table("decisions")
    if tuple(int(x["book"]) for x in rows) != titles("test"):
        raise ValueError("Incomplete decision record")
    tasks = list(jobs(chosen))
    models = restore()
    output = defaultdict(list)
    accum = defaultdict(lambda: defaultdict(list))
    for b, x, z, price in panels("test"):
        use = data["title"] == b
        np.testing.assert_array_equal(data["ids"][use], x["ids"])
        views = decisions(b, rows, tasks, len(z))
        hits = meta.hits[use]
        count = meta.count[use]
        for name, paid, a, bill in evaluated_book(x, z, price, models, rules, views, tasks):
            d = accum[name]
            for k, v in bill.items():
                d[k].append(v)
            for k, v in diagnostics(a, hits, paid).items():
                d[k].append(v)
            started = np.bitwise_count(np.bitwise_or.reduce(hits * paid, axis=1))
            d["all_checked"].append(started == count)
            d["checked_fraction"].append(started / count)
            for mode in ("single", "nested"):
                shown = views[name + "_" + mode]
                metrics = grade(shown, x["words"], hits, count, mode)
                missing = np.bitwise_count(
                    np.bitwise_or.reduce(hits[:, None, :] * shown * ~paid[:, None, :], axis=2)
                )
                metrics["from_unread"] = missing / count[:, None]
                for k, v in metrics.items():
                    d[mode + "_" + k].append(v)
        print("graded", b, len(z), flush=True)
    by_work, full = historical(meta, data["words"])
    possible = ceiling(meta.hits, data["words"], meta.count, (1024,))[:, 0] == meta.count
    pools = meta.populations()
    if (possible & pools["four"]).sum() != 250:
        raise ArithmeticError("Wrong task")
    frontier = {}
    points = {}
    for name, k, method, depth in tasks:
        t = {col: np.concatenate(seq) for col, seq in accum[name].items()}
        money = {
            j: t[j]
            for j in (
                "tokens",
                "allowance",
                "checks",
                "shared",
                "outside",
                "unchecked",
                "unchanged",
                "extra",
                "fewer",
            )
        }
        receipt = dict(
            method=name,
            n=len(meta.title),
            **{col: v.mean() for col, v in money.items()},
            total=int(t["tokens"].sum()),
            total_checks=int(t["checks"].sum()),
            low=t["checks"].min(),
            high=t["checks"].max(),
            q10=np.quantile(t["checks"], 0.1),
            q90=np.quantile(t["checks"], 0.9),
        )
        output["bills"].append(receipt)
        stats = {
            j: t[j]
            for j in (
                "logloss",
                "unseen_loss",
                "brier",
                "predicted",
                "actual",
                "unseen",
                "all_checked",
                "checked_fraction",
            )
        }
        for pop in ("primary", "unique", "four"):
            summary, _ = measures(meta.title, pools[pop], stats)
            output["forecasts"].append(dict(method=name, subset=pop, **summary))
        for mode in ("single", "nested"):
            for i, cap in enumerate(CAPS[mode]):
                values = {
                    j[len(mode) + 1 :]: v[:, i] for j, v in t.items() if j.startswith(mode + "_")
                }
                values.update(tokens=t["tokens"], checks=t["checks"])
                if mode == "single":
                    full[name] = values["complete"]
                for pop in ("primary", "four", "one", "corrected", "all"):
                    mask = pools[pop]
                    summary, by_title = measures(meta.title, mask, values)
                    output["outcomes"].append(
                        dict(
                            method=name,
                            kind=k,
                            rule=method,
                            depth=depth,
                            mode=mode,
                            cap=cap,
                            subset=pop,
                            hits=int(values["complete"][mask].sum()),
                            **summary,
                        )
                    )
                    if mode == "single" and pop in ("primary", "four"):
                        output["work"].extend(dict(method=name, subset=pop, **r) for r in by_title)
                        if pop == "primary":
                            by_work[name] = by_title
                            point = dict(
                                price=receipt["tokens"],
                                complete=summary["complete"],
                                fraction=summary["fraction"],
                                reward=summary["complete"] + 0.5 * summary["fraction"],
                            )
                            if name.startswith(("bins_", "continuous_")):
                                frontier[name] = point
                            else:
                                points[name] = point
    for key, v in points.items():
        for col in ("complete", "fraction", "reward"):
            opt = envelope(frontier, v["price"], col)
            output["envelope"].append(
                dict(
                    method=key,
                    metric=col,
                    tokens=v["price"],
                    estimate=v[col],
                    **opt,
                    change=v[col] - opt["best"],
                )
            )
    output["paired"] = compare(pairs(), by_work)
    output["changes"] = cross(full, possible, pools)
    return output


def main():
    for item in (
        "SCATTER-GRADE",
        "SCATTER-ORDERS",
        "SCATTER-FINAL",
        "SCATTER-POLICY",
        "SCATTER-LEARN",
    ):
        verify(item + ".sha256")
    rules, chosen = options()
    data = get("test")
    meta = labels(data, "test")
    output = summarize(data, meta, rules, chosen)
    for name, rows in output.items():
        write("scatter_test_" + name, rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
