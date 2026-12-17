"""Measure access losses without changing any address in the earlier novel rankings."""

import sys

import numpy as np

from src.dahlia import CAPS, COMMON, DEPTHS, ceiling, interval, ledger, paired, pools
from src.data import CACHE
from src.edge_data import digest
from src.reciprocal_grade import Labels
from src.vertex_study import verify

from .common import write
from .reciprocal_display import NAMES, check, saved, view
from .rooted_data import files, load, tab
from .volume_data import gold

BASE = CACHE / "dahlia"
ARCHIVE = BASE / "counts.npz"
LABELS = ("absent", "too_long", "outside", "pool_too_long", "packing", "returned")
PUBLIC = ("ledger", "cases", "ceilings", "gaps", "distribution", "priced", "checks")


def private():
    for receipt in (
        "RECIPROCAL-DISPLAY",
        "RECIPROCAL-DISPLAY-CODE",
        "RECIPROCAL-GRADE-CODE",
        "RECIPROCAL-RESULTS",
        "CUBE-INPUTS",
    ):
        verify(receipt + ".sha256")
    panels = {(int(r["book"]), int(r["index"])): r["status"] for r in tab("cube_test_panel")}
    cases = []
    traces = []
    checks = []
    for (b, key), receipt in zip(files("test").items(), tab("reciprocal_display"), strict=True):
        if b != int(receipt["book"]) or digest(saved(b)) != receipt["sha256"]:
            raise ArithmeticError("Order or identity mismatch")
        x = load(b, key)
        g = gold(b)
        ref = Labels.from_edition(x, g)
        ref.verify_sets()
        with np.load(saved(b)) as pages:
            t = {k: pages[k] for k in pages.files}
        check(t, ref.words)
        if not np.array_equal(t["start_rank"], x.ids):
            raise ArithmeticError("Different input order")
        for q, n in enumerate(ref.need):
            ix = np.flatnonzero(ref.support[q])
            pairs = list(zip(ref.support[q, ix], ref.words[ix], strict=True))
            all_opt = ceiling(int(n), pairs)
            long_opt = ceiling(int(n), [(m, w) for m, w in pairs if w >= 30])
            stage = panels.pop((b, q), "skip")
            if (stage == "skip") != (n != 4 or b == 37) or (stage == "absent") != (
                stage != "skip" and not ref.mapped[q]
            ):
                raise ArithmeticError("Mismatch in previous admission")
            row = dict(
                book=b,
                item=100000 * b + q,
                need=int(n),
                status=stage,
                available=all_opt.available,
                min_words=all_opt.minimum or 0,
                filtered=long_opt.available,
                filter_cost=long_opt.minimum or 0,
            )
            for tag, count in (
                ("cap", all_opt.separate),
                ("joint", all_opt.joint),
                ("short", all_opt.short),
                ("long", long_opt.separate),
            ):
                row.update(
                    {tag + str(c): v for c, v in zip(CAPS[: len(count)], count, strict=True)}
                )
            cases.append(row)
        ids = np.stack([t[k + "_rank"] for k in NAMES])
        eligible, bound, shown, paid = pools(ref.need, ref.support, ref.words, ids)
        visible = np.zeros((len(NAMES), len(ref.need), len(COMMON)), dtype="B")
        used = np.zeros_like(visible, dtype="i")
        out = np.zeros_like(visible, dtype="i")
        for j, k in enumerate(NAMES):
            mask = np.zeros_like(ref.support, bool)
            q, c = np.nonzero(ids[j] >= 0)
            mask[q, ids[j, q, c]] = True
            for z, cap in enumerate(COMMON):
                sel = view(t, k, "zoom", cap)
                grade = ref.grade(sel)
                visible[j, :, z] = np.rint(grade[:, 1] * ref.need)
                used[j, :, z] = grade[:, 3]
                out[j, :, z] = ((sel >= 0) & ~mask[np.arange(len(sel))[:, None], sel]).sum(1)
            checks.append(
                dict(
                    book=b,
                    method=k,
                    n=len(ref.need),
                    shorter=int((mask[:, ref.words < 30]).sum()),
                    nominated=len(q),
                    min_pool=int(mask.sum(1).min()),
                    priced_outside=int(out[j].sum()),
                )
            )
        traces.append((eligible, bound, shown, paid, visible, used, out))
        print("checked", b, len(cases), flush=True)
    if len(cases) != 1953 or panels:
        raise ArithmeticError("Panel changed")
    x = [np.concatenate(v, axis=2 if i < 4 else 1) for i, v in enumerate(zip(*traces, strict=True))]
    return cases, x, checks


def subsets(rows):
    def by(k):
        return np.array([int(r[k]) for r in rows])

    b = by("book")
    n = by("need")
    m = by("available") == n
    p = m & (b != 37)
    cube = np.array([r["status"] == "admit" for r in rows])
    return dict(
        all=n > 0,
        all_four=n == 4,
        primary=p,
        four=p & (n == 4),
        unique_four=(n == 4) & (b != 37),
        cube=cube,
        all_one=n == 1,
        all_two=n == 2,
        all_three=n == 3,
    )


def summarize(cases, x):
    eligible, bound, shown, paid, visible, used, out = x
    table = []
    levels = []
    gaps = []
    bins = []
    old = []

    def by(k):
        return np.array([int(r[k]) for r in cases])

    samples = subsets(cases)
    prior = {
        (r["subset"], r["method"], int(r["budget"])): int(r["hits"])
        for r in tab("reciprocal_scores")
        if r["view"] == "zoom"
    }
    for name, use in samples.items():
        b = by("book")[use]
        n = by("need")[use]
        a = by("available")[use]
        minimum = by("min_words")[use]
        filtered = by("filtered")[use]
        paths = np.stack([by("joint" + str(c))[use] for c in CAPS], 1)
        short = np.stack([by("short" + str(c))[use] for c in CAPS[:3]], 1)
        targets = np.stack([by("cap" + str(c))[use] for c in CAPS], 1)
        best = a == n
        lost = (paths != targets).any(1)
        missed = (short != targets[:, :3]).any(1)
        exact = minimum[best]
        if not np.array_equal(best, minimum > 0) or not np.all(
            (filtered == n) == (by("filter_cost")[use] > 0)
        ):
            raise ArithmeticError("Invalid minimum cost")
        tag = dict(
            subset=name, n=len(n), works=len(np.unique(np.where(b == 37, 35, b))), needed=n.sum()
        )
        bins.append(
            dict(
                **tag,
                available=best.sum(),
                eligible=(filtered == n).sum(),
                cost_min=exact.min(),
                cost_p10=np.quantile(exact, 0.10),
                cost_p25=np.quantile(exact, 0.25),
                median=np.median(exact),
                p75=np.quantile(exact, 0.75),
                p90=np.quantile(exact, 0.90),
                maximum=exact.max(),
                joint_loss=lost.sum(),
                short_loss=missed.sum(),
                lost_marks=(targets - paths).sum(),
                short_lost=(targets[:, :3] - short).sum(),
            )
        )
        for i, cap in enumerate(CAPS):
            t = targets[:, i]
            retained = by("long" + str(cap))[use]
            if not np.array_equal(t == n, best & (minimum <= cap)) or not np.array_equal(
                retained == n, (filtered == n) & (by("filter_cost")[use] <= cap)
            ):
                raise ArithmeticError("Inconsistent shortest set")
            fields = dict(**tag, width=cap)
            levels.append(
                dict(
                    **fields,
                    missing=(a < n).sum(),
                    long=((a == n) & (t < n)).sum(),
                    possible=(t == n).sum(),
                    marks=t.sum(),
                    fraction=100 * (t / n).mean(),
                    fraction30=100 * (retained / n).mean(),
                    complete30=(retained == n).sum(),
                    joint=(paths[:, i] == n).sum(),
                    **{f"found{j}": (t == j).sum() for j in range(5)},
                )
            )
            if cap in COMMON:
                k = COMMON.index(cap)
                for j, method in enumerate(NAMES):
                    r = visible[j, :, k][use]
                    if np.any(r > t) or (
                        name in ("all", "all_four", "primary", "four")
                        and prior[name, method, cap] != (r == n).sum()
                    ):
                        raise ArithmeticError("Earlier display changed")
                    old.append(
                        dict(
                            **fields,
                            method=method,
                            complete=(r == n).sum(),
                            marks=r.sum(),
                            fraction=100 * (r / n).mean(),
                            words=used[j, :, k][use].mean(),
                            absent_from_rank512=out[j, :, k][use].sum(),
                        )
                    )
            for d, depth in enumerate(DEPTHS):
                support = eligible[d][:, use].T
                pool = bound[d, :, :, i][:, use].T
                read = shown[d, :, :, i][:, use].T
                spent = paid[d, :, :, i][:, use].T
                size = dict(**fields, depth=depth)
                if np.any(pool > t[:, None]) or np.any(pool > support) or np.any(spent > cap):
                    raise ArithmeticError("Invalid pool ceilings")
                for j, method in enumerate((*NAMES, "union")):
                    ok = method != "union"
                    r = read[:, j] if ok else pool[:, j]
                    losses = ledger(n, a, t, support[:, j], pool[:, j], r)
                    record = dict(zip(LABELS, losses, strict=True))
                    if not ok:
                        record["returned"] = record["packing"] = ""
                    table.append(
                        dict(
                            **size,
                            method=method,
                            **record,
                            access=(support[:, j] == n).sum(),
                            could=(pool[:, j] == n).sum(),
                            pool_fraction=100 * (pool[:, j] / n).mean(),
                            fraction=100 * (r / n).mean() if ok else "",
                            words=spent[:, j].mean() if ok else "",
                        )
                    )
                if name in ("all", "all_four", "primary", "four"):
                    for score in ("complete", "fraction"):

                        def value(v, score=score, n=n):
                            return (
                                (v == n[:, None]).astype("d")
                                if score == "complete"
                                else v / n[:, None]
                            )

                        xval = paired(
                            b,
                            dict(
                                whole=value(t[:, None]),
                                union=value(pool[:, [-1]]),
                                pool=value(pool[:, :-1]),
                                read=value(read),
                            ),
                        )
                        for high, low in (
                            ("whole", "pool"),
                            ("union", "pool"),
                            ("pool", "read"),
                            ("whole", "read"),
                        ):
                            gaps.append(
                                dict(
                                    **size,
                                    score=score,
                                    high=high,
                                    low=low,
                                    first=xval[high][0],
                                    second=xval[low][0],
                                    **interval(xval[high] - xval[low]),
                                )
                            )
        print(name, len(n), len(exact), int(missed.sum()), flush=True)
    return table, levels, gaps, bins, old


def compare(name, expected):
    rows = tab("dahlia_" + name)
    if rows != [{k: str(v) for k, v in row.items()} for row in expected]:
        raise ArithmeticError("Changed " + name)


def run(mode):
    if mode not in ("write", "verify"):
        raise ValueError(mode)
    cases, x, checks = private()
    ledger_rows, levels, gaps, bins, old = summarize(cases, x)
    if mode == "write":
        BASE.mkdir(exist_ok=True)
        np.savez_compressed(ARCHIVE, *x)
    with np.load(ARCHIVE) as y:
        for i, v in enumerate(x):
            if not np.array_equal(y[f"arr_{i}"], v):
                raise ArithmeticError("Changed replay")
    for name, rows in zip(
        PUBLIC, (ledger_rows, cases, levels, gaps, bins, old, checks), strict=True
    ):
        if mode == "write":
            write("dahlia_" + name, rows)
        compare(name, rows)
    if mode == "write":
        write(
            "dahlia_record",
            [dict(name="counts", sha256=digest(ARCHIVE), size=ARCHIVE.stat().st_size)],
        )
    compare("record", [dict(name="counts", sha256=digest(ARCHIVE), size=ARCHIVE.stat().st_size)])
    print(mode, "verified", len(cases), len(ledger_rows), len(gaps))


if __name__ == "__main__":
    run(sys.argv[1])
