"""Grade the complete adaptive schedule after the writer, cutoffs and price gates are locked."""


import numpy as np

from src.absence import measure
from src.absence_mixture import envelope
from src.data import RESULTS

from .absence_gate import HEADS
from .common import write


def levels(method, head):
    return ["early_" + head, "mid_" + head, method]


STATIC = ["early_linear", "early_flow", "mid_linear", "mid_flow", "ends", "many"]
SAME = ["early_flow", "mid_flow", "many"]
PRIMARY = ["option_500", "direct_500", "confidence_500"]


def memory(fold, head):
    with (
        np.load(RESULTS / f"absence_{fold}_paired.npz") as f,
        np.load(RESULTS / f"absence_{fold}_depths_{head}.npz") as d,
    ):
        baseline = {k: f[k][:, :4].astype("l") for k in STATIC}
        roles = f["role"]
        tokens = d["tokens"]
        plans = {k: d[k] for k in d.files if k != "tokens"}
    return baseline, roles, tokens, plans


def summarize(arms, prices, against):
    n = len(arms[0])
    rows = []
    for arm, price in zip(arms, prices, strict=True):
        tp, tn, p, a = map(int, arm.sum(0))
        local = arm[:, :2].sum(1)
        full = against[:, :2].sum(1)
        rows.append(
            dict(
                n=n,
                **measure(tp, tn, p, a, n),
                cost=int(price.sum()),
                lost=int((local < full).sum()),
                fixed=int((local > full).sum()),
                lost_positive=int((arm[:, 0] < against[:, 0]).sum()),
                lost_negative=int((arm[:, 1] < against[:, 1]).sum()),
            )
        )
    return rows


def alternatives(total, price, at, rules, exact):
    i = [STATIC.index(name) for name in rules]
    return envelope(total[..., i, 0], total[..., i, 2], total[..., 0, 3], price[..., i], at, exact)


def slab(policies, head, base, prices):
    points = np.stack([base[k].sum(0) for k in STATIC])
    costs = np.array([prices[k].sum() for k in STATIC])
    out = []
    for key in policies:
        r = prices[key].sum()
        row = {}
        for tag, rules, exact in (
            ("upper", STATIC, False),
            ("same", levels("many", head), False),
            ("match", STATIC, True),
        ):
            f, i, j, u = alternatives(points, costs, r, rules, exact)
            row.update(
                {
                    tag: float(f),
                    tag + "_a": rules[int(i)],
                    tag + "_b": rules[int(j)],
                    tag + "_share": float(u),
                }
            )
        out.append(row)
    return out


def review(fold, head):
    base, roles, tokens, paths = memory(fold, head)
    choice = np.stack([base[name] for name in levels("many", head)], axis=1)
    prices = {name: tokens * k for name, k in zip(STATIC, [1, 1, 2, 2, 3, 3], strict=True)}
    for name, p in paths.items():
        base[name] = choice[np.arange(len(p)), p - 1]
        prices[name] = tokens * p
    label = list(base)
    stats = summarize([base[k] for k in label], [prices[k] for k in label], base["many"])
    mixtures = slab(label, head, base, prices)
    rows = []
    for key, summary, extra in zip(label, stats, mixtures, strict=True):
        rows.append(
            dict(
                fold=fold,
                head=head,
                method=key,
                frac=summary["cost"] / prices["many"].sum(),
                **summary,
                **extra,
            )
        )
    keep = STATIC + PRIMARY
    reviewed = np.stack([np.column_stack([base[k], prices[k]]) for k in keep], axis=1)
    return rows, {name: reviewed[roles == name].sum(0) for name in np.unique(roles)}


def assess(counts):
    # dimensions are bootstrap, fold, policy, count.
    totals = counts[..., :4]
    cost = counts[..., 4]
    f = 2 * totals[..., 0] / np.maximum(1, totals[..., 2] + totals[..., 3])
    amount = cost / np.maximum(1, cost[..., 5, None])
    methods = STATIC + PRIMARY
    report = {k: f[..., i].mean(1) for i, k in enumerate(methods)}
    for label, idx in (("upper", STATIC), ("same", SAME), ("match", STATIC)):
        v, *_ = alternatives(totals, cost, cost[..., len(STATIC)], idx, label == "match")
        report[label] = v.mean(1)
    report["cost"] = amount[..., len(STATIC)].mean(1)
    report["work"] = cost[..., len(STATIC)].sum(1) / cost[..., 5].sum(1)
    return report


def interval(by_fold, seed=230410, draws=5000):
    roles = sorted(set.union(*(set(d) for d in by_fold)))
    table = np.zeros((len(roles), len(by_fold), len(STATIC) + len(PRIMARY), 5))
    for f, groups in enumerate(by_fold):
        for r, v in groups.items():
            table[roles.index(r), f] = v
    point = assess(table.sum(0)[None])
    rng = np.random.default_rng(seed)
    output = []
    flat = table.reshape(len(table), -1)
    for start in range(0, draws, 100):
        weights = rng.multinomial(
            len(roles), np.ones(len(roles)) / len(roles), min(draws - start, 100)
        )
        groups = (weights @ flat).reshape(len(weights), *table.shape[1:])
        if (groups[:, :, 0, 4] <= 0).any():
            raise ValueError("Empty fold in resample")
        output.append(assess(groups))
    query = PRIMARY[0]
    rows = []
    for k in ("upper", "same", "match", "many", "direct_500", "confidence_500", "cost", "work"):
        paid = k in ("cost", "work")
        changes = np.concatenate([t[k] if paid else t[query] - t[k] for t in output])
        med = point[k][0] if paid else point[query][0]
        ref = 0.0 if paid else point[k][0]
        lo, hi = np.quantile(changes, [0.025, 0.975])
        lower, upper = np.quantile(changes, [0.025 / 4, 1 - 0.025 / 4])
        rows.append(
            dict(
                method=query,
                base=k,
                metric=k if paid else "f1",
                value=med,
                control=ref,
                difference=med - ref,
                primary=k in ("upper", "many", "direct_500", "confidence_500"),
                lo=lo,
                hi=hi,
                adjusted_lo=lower,
                adjusted_hi=upper,
                draws=draws,
                roles=len(roles),
                folds=len(by_fold),
                seed=seed,
            )
        )
    return rows


def aggregate(rows):
    results = []
    for key in dict.fromkeys((r["head"], r["method"]) for r in rows):
        entries = [r for r in rows if (r["head"], r["method"]) == key]
        if len(entries) != 10:
            raise ValueError("Missing depth")
        sums = {
            col: sum(r[col] for r in entries)
            for col in (
                "n",
                "cost",
                "lost",
                "lost_positive",
                "lost_negative",
                "fixed",
                "correct",
                "failures",
                "returned",
                "positives",
                "negatives",
                "withheld",
            )
        }
        means = {
            col: float(np.mean([r[col] for r in entries]))
            for col in ("precision", "recall", "tnr", "em", "f1", "upper", "same", "match", "frac")
        }
        results.append(dict(head=key[0], method=key[1], **sums, **means))
    return results


def main():
    all_rows = []
    parts = []
    for head in HEADS:
        for i in range(10):
            data, stats = review(i, head)
            all_rows.extend(data)
            if head == "flow":
                parts.append(stats)
    write("absence_budget_detail", all_rows)
    write("absence_budget", aggregate(all_rows))
    data = interval(parts)
    write("absence_budget_effects", data)
    for row in data:
        print(
            row["base"],
            *[round(row[k] * 100, 3) for k in ("difference", "adjusted_lo", "adjusted_hi")],
            flush=True,
        )


if __name__ == "__main__":
    main()
