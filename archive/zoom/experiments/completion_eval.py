"""Price a set of eight addresses. Collect real and predicted changes independently."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.coalition import observed
from src.data import OUT, RESULTS
from src.display_set import prefix, solve
from src.fragment_rank import marks

from .common import bootstrap, write
from .completion_fit import CROSS, Reader
from .fragment_eval import CHOICE as DIRECT
from .fragment_eval import FIGURES, SCORES
from .hop_data import titles
from .hop_eval import Evidence, records
from .path_review import VIEWS
from .word_limits import full_labels

CLOCK = time.perf_counter
CHOICE = OUT / "completion-choice.json"
POLICIES = ("direct", "single", "mode", "inclusion", "share", "local", "complete", "joint")


def rank(z):
    return np.argsort(-z, axis=1, kind="stable")


def infer(reader, j):
    start = CLOCK()
    data = reader.inputs(j)
    opened = CLOCK()
    t = reader.counts(data[1])
    counted = CLOCK()
    one = reader.forecast(data, t, "single")
    single = CLOCK()
    law = reader.forecast(data, t)
    both = CLOCK()
    direct = rank(data[2])
    ix = (law.topic * t.sum(axis=2)[:, :, None]).sum(1).argmax(1)
    share = rank(law.share)
    orders = dict(
        direct=direct,
        single=rank(one.share),
        mode=rank(law.w[np.arange(len(ix)), ix]),
        inclusion=rank(law.hit),
        share=share,
    )
    if not np.allclose(
        np.take_along_axis(data[2], orders["single"], 1),
        np.take_along_axis(data[2], orders["direct"], 1),
        rtol=0,
        atol=1e-10,
    ):
        raise ArithmeticError("Single component should preserve rank up to ties")
    sorted_at = CLOCK()
    stats = {}
    for k in ("local", "complete", "joint"):
        pick, log = solve(
            law, alpha=0.0 if k == "complete" else 0.5, only=k == "local", swaps=k == "local"
        )
        stats[k] = log
        orders[k] = prefix(pick, share)
    ended = CLOCK()
    return (
        data,
        one,
        law,
        orders,
        stats,
        dict(
            book=j,
            method=reader.name,
            n=len(t),
            load=opened - start,
            counts=counted - opened,
            single=single - counted,
            mixture=both - single,
            ranking=sorted_at - both,
            searches=ended - sorted_at,
        ),
    )


def hits_by_order(ids, hit, cost, needed):
    match = (
        np.bitwise_count(np.bitwise_or.accumulate(np.take_along_axis(hit, ids, axis=1), axis=1))
        / needed[:, None]
    )
    u = match[:, np.array(VIEWS) - 1].mean(1)
    success = match[:, 7] == 1
    return dict(
        **{f"p{k}": (match[:, k - 1] == 1).astype("d") for k in [*VIEWS, 16, 32]},
        fraction=u,
        f8=match[:, 7],
        words8=cost[ids[:, :8]].sum(1),
        any8=(match[:, 7] > 0).astype("d"),
        reward=success + 0.5 * u,
    )


def predicted(law, order):
    n = len(order)
    z = np.zeros((n, law.w.shape[1], 5))
    z[:, :, 0] = 1.0
    for p in order[:, :8].T:
        z[:, :, 1:] += law.w[np.arange(n), :, p, None] * z[:, :, :-1]
    full = (z[:, :, 1:] * law.complete).sum((1, 2))
    part = (
        np.take_along_axis(law.share, order[:, :8], axis=1)
        .cumsum(1)[:, np.array(VIEWS) - 1]
        .mean(1)
    )
    return dict(full=full, fraction=part, reward=full + 0.5 * part)


def evaluate(j, reader):
    data, single, law, orders, stats, clocks = infer(reader, j)
    # First access to labels, once all orders have been determined.
    x, y = records(j, "volume")
    meta = Evidence(x, y)
    truth = full_labels(x, y)
    ix, target, total = marks(y, data[0])
    rows = []
    actual = {}
    forecast = {}
    order_views = {}
    calibrated = []
    for name, p in orders.items():
        key = reader.name + "/" + name
        first = np.take_along_axis(data[0], p[:, :32], axis=1)
        order_views[name] = first
        metrics = hits_by_order(first, truth["hits"], truth["words"], truth["needed"])
        actual[name] = metrics
        forecast[name] = predicted(law, p)
        if name in stats:
            sample = forecast[name]["full" if name == "complete" else "reward"]
            np.testing.assert_allclose(sample, stats[name]["value"], atol=1e-10, rtol=0)
        subsets = meta.subsets("volume") if j != 37 else {}
        subsets["denominator"] = np.ones(meta.n, bool)
        subsets["corrected"] = meta.aligned
        for tag, mask in subsets.items():
            if not mask.any():
                continue
            summary = dict(book=j, method=key, subset=tag, n=int(mask.sum()))
            for k, val in metrics.items():
                a = val
                if k != "words8" and tag in ("denominator", "all"):
                    a = a * meta.aligned * (j != 37)
                summary[k] = a[mask].mean()
            rows.append(summary)
    for variant, dist in [("single", single), ("mixture", law)]:
        if not len(ix):
            continue
        model = reader.data[variant]
        m, f = data[3][ix], data[4][ix, total]
        if variant == "single":
            m = m[:, :1]
            f = f[:, :1]
        logp, post, _, _ = observed(model, data[2][ix], m, target, f)
        h = target.sum(1)
        probs = dist.counts[ix, total, h]
        calibrated.append(
            dict(
                book=j,
                method=reader.name,
                law=variant,
                n=len(ix),
                out=int((h < total).sum()),
                missing=int((probs == 0).sum()),
                count_floor_nll=-np.log(np.maximum(1e-12, probs)).mean(),
                conditional_nll=-logp.mean(),
                brier=((target - dist.hit[ix]) ** 2).sum(1).mean(),
                topic=1 - post[:, 0].mean(),
                forecast_share=dist.share[ix].sum(1).mean(),
                observed_share=(h / total).mean(),
            )
        )
    changes = []
    use = meta.aligned
    if use.any() and j != 37:
        for comparison in ("direct", "inclusion", "share", "local", "mode", "complete"):
            out = dict(book=j, method=reader.name, control=comparison, n=int(use.sum()))
            a, b = (order_views[k][use, :8] for k in ("joint", comparison))
            out.update(
                ordered=(a != b).any(1).sum(), membership=(np.sort(a) != np.sort(b)).any(1).sum()
            )
            for k in ("p8", "fraction", "reward"):
                diff = actual["joint"][k][use] - actual[comparison][k][use]
                pred = "full" if k == "p8" else k
                out[k + "_wins"] = (diff > 1e-10).sum()
                out[k + "_losses"] = (diff < -1e-10).sum()
                out[k + "_real"] = diff.mean()
                out[k + "_pred"] = (
                    forecast["joint"][pred][use] - forecast[comparison][pred][use]
                ).mean()
            changes.append(out)
    search = []
    for k, d in stats.items():
        record = dict(book=j, method=reader.name, variant=k, n=meta.n)
        for label, v in d.items():
            record[label] = np.mean(v)
            record["worst_" + label] = np.max(v)
        gap = d["upper"] - d["value"]
        record["miss"] = int((gap > 1e-9).sum()) if k != "local" else -1
        record["gap"] = gap.max() if k != "local" else -1.0
        search.append(record)
    return rows, clocks, changes, calibrated, search


def aggregate(frame):
    assert not frame.duplicated(["method", "subset", "book"]).any()
    return (
        frame.groupby(["method", "subset"], as_index=False)
        .agg({**{k: "mean" for k in (*SCORES, "reward")}, "book": "size", "n": "sum"})
        .rename(columns={"book": "books"})
    )


def select(score):
    pool = score[score.subset == "primary"]

    def winner(names):
        z = pool[pool.method.isin(names)].sort_values(
            ["reward", "p8", "fraction", "method"], ascending=[False, False, False, True]
        )
        return z.iloc[0].method

    joint = [f"{k}/joint" for k in CROSS]
    return dict(
        reader=winner(joint),
        free=winner(joint[:-1]),
        direct=winner(FIGURES),
        earlier=winner(["both_all", "large_all", "large_local", "small_all", "bare"]),
    )


def differences(frame, choice):
    old = json.loads(DIRECT.read_text())
    refs = [
        *choice.values(),
        *old["any"].values(),
        *old["free"].values(),
        *old["review"].values(),
        *old["path"].values(),
        "both_all",
        "large_all",
        "ettin400",
        "path_16",
    ]
    pairs = set()
    for arm in CROSS:
        for control in [*refs, *[arm + "/" + p for p in POLICIES]]:
            pairs.add((arm + "/joint", control))
        pairs.add((arm + "/share", arm + "/direct"))
    out = []
    for sub in ("primary", "hop4", "distant", "denominator", "corrected"):
        d = frame[frame.subset == sub]
        lookup = {k: b.sort_values("book") for k, b in d.groupby("method")}
        for name, other in sorted(pairs):
            if name == other:
                continue
            x, y = lookup[name], lookup[other]
            np.testing.assert_array_equal(x[["book", "n"]], y[["book", "n"]])
            group = np.where(x.book == 37, 35, x.book)
            for k in (
                ("reward", "p8", "fraction", "p32", "words8")
                if sub == "primary"
                else ("reward", "p8", "fraction")
            ):
                m, lo, hi = bootstrap(x[k].to_numpy() - y[k].to_numpy(), group, n=5000)
                out.append(
                    dict(
                        method=name,
                        control=other,
                        subset=sub,
                        measure=k,
                        n=int(x.n.sum()),
                        books=len(x),
                        groups=len(set(group)),
                        mean=x[k].mean(),
                        other=y[k].mean(),
                        delta=m,
                        lo=lo,
                        hi=hi,
                    )
                )
    return out


def run(part):
    if part not in ("val", "test"):
        raise ValueError("Check phase")
    records, clocks, changes, calib, search = [], [], [], [], []
    for name in CROSS:
        reader = Reader(name)
        for j in titles(part):
            r, t, c, e, d = evaluate(j, reader)
            records.extend(r)
            clocks.append(t)
            changes.extend(c)
            calib.extend(e)
            search.extend(d)
            print(
                part,
                name,
                j,
                d[-1]["miss"],
                round(d[-1]["nodes"], 2),
                round(d[-1]["retained"], 2),
                flush=True,
            )
    ref = pd.read_csv(RESULTS / f"fragment_{part}_books.csv")
    ref["reward"] = ref.p8 + 0.5 * ref.fraction
    combined = pd.concat([pd.DataFrame(records), ref], ignore_index=True)
    test = combined[combined.subset == "primary"].pivot(
        index="book", columns="method", values=["p8", "fraction"]
    )
    for k in CROSS:
        for metric in ("p8", "fraction"):
            np.testing.assert_allclose(
                test[metric, k + "/direct"], test[metric, k], rtol=0, atol=1e-12
            )
    mean = aggregate(combined)
    if part == "val":
        choice = select(mean)
        CHOICE.write_text(json.dumps(choice, indent=2) + "\n")
    else:
        choice = json.loads(CHOICE.read_text())
    print(choice, flush=True)
    z = mean[
        (mean.subset == "primary")
        & (mean.method.str.contains("/") | mean.method.isin(choice.values()))
    ]
    print(
        z[["method", "reward", "p8", "fraction", "words8"]]
        .sort_values("reward", ascending=False)
        .to_string(index=False),
        flush=True,
    )
    tag = f"completion_{part}"
    mean.to_csv(RESULTS / f"{tag}.csv", index=False)
    combined.to_csv(RESULTS / f"{tag}_books.csv", index=False)
    for k, v in [
        ("changes", changes),
        ("time", clocks),
        ("calibration", calib),
        ("search", search),
        ("diff", differences(combined, choice)),
    ]:
        write(tag + "_" + k, v)


if __name__ == "__main__":
    run(sys.argv[1])
