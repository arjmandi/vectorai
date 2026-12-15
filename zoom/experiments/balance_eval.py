"""Share-preserving posterior inference and conditional performance on unseen titles."""

import sys
import time

import numpy as np
import pandas as pd

from src.balance import integrate
from src.coalition import observed
from src.data import RESULTS
from src.display_set import prefix, solve
from src.fragment_rank import marks

from .common import bootstrap, write
from .completion_eval import CROSS, Reader, aggregate, hits_by_order, predicted, rank
from .hop_data import titles
from .hop_eval import Evidence, records
from .word_limits import full_labels

CLOCK = time.perf_counter


def distribution(reader, j):
    t = CLOCK()
    data = reader.inputs(j)
    b = CLOCK()
    counts = reader.counts(data[1])
    u = reader.forecast(data, counts)
    target = reader.forecast(data, counts, "single")
    done = CLOCK()
    return data, u, target, dict(open=b - t, compute=done - b)


def run_one(reader, j):
    data, initial, target, timing = distribution(reader, j)
    t = CLOCK()
    proj = integrate(initial, target)
    corrected = proj.apply(initial, target)
    timing["equation"] = CLOCK() - t
    t = CLOCK()
    order = rank(target.share)
    raw = rank(data[2])
    old = prefix(solve(initial)[0], rank(initial.share))
    proposed, log = solve(corrected)
    timing["choose"] = CLOCK() - t
    ordered = dict(
        selection=prefix(proposed, order),
        pure=prefix(solve(corrected, alpha=0.0)[0], order),
        local=prefix(solve(corrected, only=True, swaps=True)[0], order),
        direct=raw,
        target=order,
        previous=old,
    )
    estimates = {k: predicted(corrected, p) for k, p in ordered.items()}
    np.testing.assert_allclose(estimates["selection"]["reward"], log["value"], atol=1.0e-10, rtol=0)
    # Access to labels only after deciding.
    x, y = records(j, "volume")
    meta = Evidence(x, y)
    truth = full_labels(x, y)
    index, hit, total = marks(y, data[0])
    rows = []
    actual = {}
    views = {}
    for label, seq in ordered.items():
        first = np.take_along_axis(data[0], seq[:, :32], axis=1)
        views[label] = first[:, :8]
        metrics = hits_by_order(first, truth["hits"], truth["words"], truth["needed"])
        actual[label] = metrics
        groups = meta.subsets("volume") if j != 37 else {}
        groups["denominator"] = np.ones(meta.n, bool)
        groups["corrected"] = meta.aligned
        for tag, mask in groups.items():
            if not mask.any():
                continue
            summary = dict(book=j, method=reader.name + "/" + label, subset=tag, n=int(mask.sum()))
            for k, val in metrics.items():
                a = val
                if k != "words8" and tag in ("denominator", "all"):
                    a = a * meta.aligned * (j != 37)
                summary[k] = a[mask].mean()
            rows.append(summary)
    score = []
    changes = []
    if len(index):
        for key, d in [("single", target), ("mixture", initial), ("balanced", corrected)]:
            theta = reader.data["single" if key == "single" else "mixture"]
            u = data[2][index]
            m = data[3][index]
            f = data[4][index, total]
            if key == "balanced":
                u = u + proj.delta[index] / theta[0]
                u -= u.max(1, keepdims=True)
            if key == "single":
                m = m[:, :1]
                f = f[:, :1]
            lp = observed(theta, u, m, hit, f)[0]
            score.append(
                dict(
                    book=j,
                    method=reader.name,
                    law=key,
                    n=len(index),
                    nll=-lp.mean(),
                    brier=((d.hit[index] - hit) ** 2).sum(1).mean(),
                    fraction_brier=((d.share[index] - hit / total[:, None]) ** 2).sum(1).mean(),
                )
            )
    mask = meta.aligned
    if mask.any() and j != 37:
        for alt in ("direct", "previous", "target", "pure", "local"):
            a, b = views["selection"][mask], views[alt][mask]
            v = dict(
                book=j,
                method=reader.name,
                n=int(mask.sum()),
                control=alt,
                ordered=(a != b).any(1).sum(),
                changed=(np.sort(a, axis=1) != np.sort(b, axis=1)).any(1).sum(),
            )
            for k in ("p8", "fraction", "reward"):
                diff = actual["selection"][k][mask] - actual[alt][k][mask]
                item = "full" if k == "p8" else k
                v[k + "_win"] = (diff > 1e-10).sum()
                v[k + "_loss"] = (diff < -1e-10).sum()
                v[k + "_pred"] = (
                    estimates["selection"][item][mask] - estimates[alt][item][mask]
                ).mean()
                v[k + "_real"] = diff.mean()
            changes.append(v)
    info = dict(
        book=j,
        method=reader.name,
        n=meta.n,
        **timing,
        misses=int(np.sum(proj.report["bound"] > 1e-5)),
        unfinished=int(np.sum(log["upper"] - log["value"] > 1e-9)),
        max_gap=float((log["upper"] - log["value"]).max()),
    )
    for name, value in proj.report.items():
        info[name] = value.mean()
        info[name + "_max"] = value.max()
    return rows, score, changes, info


def compare(frame):
    rows = []
    for label in ("primary", "hop4", "distant", "denominator", "corrected"):
        a = frame[frame.subset == label]
        lookup = {k: b.sort_values("book") for k, b in a.groupby("method")}
        for name in CROSS:
            arms = [name + "/" + a for a in ("direct", "previous", "target", "pure", "local")]
            for old in [*arms, "both_all", "full_large", "large_all"]:
                new = name + "/selection"
                x, y = lookup[new], lookup[old]
                np.testing.assert_array_equal(x[["book", "n"]], y[["book", "n"]])
                for k in (
                    ("reward", "p8", "fraction", "words8")
                    if label == "primary"
                    else ("reward", "p8", "fraction")
                ):
                    group = np.where(x.book == 37, 35, x.book)
                    m, lo, hi = bootstrap(x[k].to_numpy() - y[k].to_numpy(), group, n=5000)
                    rows.append(
                        dict(
                            subset=label,
                            method=new,
                            control=old,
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
    return rows


def run(part):
    if part not in ["val", "test"]:
        raise ValueError("Check phase")
    books, calibration, changes, work = [], [], [], []
    for name in CROSS:
        r = Reader(name)
        for j in titles(part):
            a, c, v, w = run_one(r, j)
            books.extend(a)
            calibration.extend(c)
            changes.extend(v)
            work.append(w)
            print(
                name,
                j,
                w["misses"],
                w["unfinished"],
                round(w["steps"], 2),
                w["steps_max"],
                flush=True,
            )
    tag = f"balance_{part}"
    all_rows = pd.DataFrame(books)
    previous = pd.read_csv(RESULTS / f"completion_{part}_books.csv")
    pivot = previous[previous.subset == "primary"].pivot(
        index="book", columns="method", values=["p8", "fraction"]
    )
    new = all_rows[all_rows.subset == "primary"].pivot(
        index="book", columns="method", values=["p8", "fraction"]
    )
    for arm in CROSS:
        for k in ("p8", "fraction"):
            np.testing.assert_allclose(new[k, arm + "/direct"], pivot[k, arm], rtol=0, atol=1.0e-12)
            np.testing.assert_allclose(
                new[k, arm + "/previous"], pivot[k, arm + "/joint"], rtol=0, atol=1.0e-12
            )
    all_rows = pd.concat(
        [all_rows, previous[previous.method.isin(["both_all", "full_large", "large_all"])]],
        ignore_index=True,
    )
    tab = aggregate(all_rows)
    print(
        tab[tab.subset == "primary"][["method", "reward", "p8", "fraction", "words8"]]
        .sort_values("reward", ascending=False)
        .to_string(index=False),
        flush=True,
    )
    tab.to_csv(RESULTS / f"{tag}.csv", index=False)
    all_rows.to_csv(RESULTS / f"{tag}_books.csv", index=False)
    for k, data in [
        ("calibration", calibration),
        ("changes", changes),
        ("work", work),
        ("diff", compare(all_rows)),
    ]:
        write(tag + "_" + k, data)


if __name__ == "__main__":
    run(sys.argv[1])
