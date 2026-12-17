"""Report exact work, forecast certification and independent evidence grades."""

import sys

import numpy as np

from src.data import OUT, RESULTS
from src.guten import check
from src.guten_price import price_draws
from src.velocity_store import check_seals
from src.veto import MODES, RATIOS

from .common import write
from .reader_replay import records
from .veto_views import SELECT, arrays, load


def grade_plan(v, h, bounds, fees, timing):
    check(
        h.shape == (1800, len(MODES), 3)
        and np.isin(h, [0, 1]).all()
        and bounds["methods"].tolist() == list(SELECT)
        and np.array_equal(v["books"], [int(r["book"]) for r in timing])
    )
    h = h.astype(int)
    rng = price_draws(201227, 10000, 60)
    original = v["tokens"][:, 0]
    level = h[:, 0]
    amount = v["gain"].sum(axis=2)
    ref = amount[:, 0]
    check((ref >= 0).all() and (amount <= ref[:, None]).all())

    def sums(arr):
        return arr.reshape(60, 30).sum(axis=1)

    def interval(x):
        return np.quantile(x[1:], [0.025, 0.975])

    def read_cost(ids):
        mask = ids >= 0
        check(
            (
                np.sort(np.where(mask, ids, 32), axis=-1)[:, :-1]
                != np.sort(np.where(mask, ids, 33), axis=-1)[:, 1:]
            ).all()
        )
        check((mask[:, :-1] >= mask[:, 1:]).all() and (ids >= -1).all() and (ids < 32).all())
        return (np.take_along_axis(fees, ids, axis=-1) * mask).sum(axis=1)

    def dist(arr, label):
        return {
            label + q: np.quantile(arr, t, method="inverted_cdf")
            for q, t in zip(
                ("min", "p10", "p50", "p90", "p95", "p99", "max"),
                (0, 0.1, 0.5, 0.9, 0.95, 0.99, 1),
                strict=True,
            )
        }

    summary, books, limits, distribution = [], [], [], []
    for j, k in enumerate(MODES):
        x = v["start"][:, j]
        a = h[:, j]
        changed = (x != v["start"][:, 0]).any(-1)
        unknown = (v["gain"][:, j] != v["known"][:, j]).any(-1)
        tokens = v["tokens"][:, j]
        asked = v["asked"][:, j]
        p, q = RATIOS.get(k, (1, 1))
        check((p * ref <= q * amount[:, j]).all())
        if p == q:
            check(not changed.any() and np.array_equal(a, level))
        if k in ("middle", "score", "same_score"):
            check(not unknown.any())
        check(np.array_equal(tokens, read_cost(v["order"][:, j])))
        check(np.array_equal(asked, (v["order"][:, j] >= 0).sum(axis=1)))
        check(np.array_equal(v["full"][:, j], fees.sum(axis=1)))
        if k in ("same_score", "same_address"):
            keep = v["order"][:, j] >= 0
            check(
                np.array_equal(v["order"][:, j][keep], v["order"][:, 0][keep])
                and (tokens <= v["tokens"][:, j - 1]).all()
            )
        fraction = np.divide(amount[:, j], ref, out=np.ones_like(ref, float), where=ref != 0)
        gain = np.maximum(0, a - level)
        loss = np.maximum(0, level - a)
        diff = (a - level).sum(axis=1)
        seconds = np.array([float(t[k]) for t in timing])
        rate = (rng @ sums(tokens)) / (rng @ sums(original))
        improvement = (rng @ sums(diff)) / 54
        tl, th = interval(rate)
        dl, dh = interval(improvement)
        summary.append(
            dict(
                method=k,
                p=p,
                q=q,
                n=len(x),
                reads=asked.sum(),
                tokens=tokens.sum(),
                all_input=fees.sum(),
                share=tokens.sum() / fees.sum(),
                relative=rate[0],
                relative_low=tl,
                relative_high=th,
                fewer=(tokens < original).sum(),
                more=(tokens > original).sum(),
                same=(tokens == original).sum(),
                exact_change=changed.sum(),
                moved_views=(x != v["start"][:, 0]).sum(),
                unknown=unknown.sum(),
                min_fraction=fraction.min(),
                mean_fraction=fraction.mean(),
                hits48=a[:, 0].sum(),
                hits112=a[:, 1].sum(),
                hits224=a[:, 2].sum(),
                hits=a.sum(),
                rate=a.mean(),
                gained=gain.sum(),
                lost=loss.sum(),
                gain_questions=(diff > 0).sum(),
                loss_questions=(diff < 0).sum(),
                diff_pp=improvement[0],
                diff_low=dl,
                diff_high=dh,
                pass_work=int(2 * tokens.sum() <= original.sum()),
                pass_hits=int(a.sum() >= level.sum() - 54),
                pass_both=int(2 * tokens.sum() <= original.sum() and a.sum() >= level.sum() - 54),
                tests=v["tests"][:, j].sum(),
                integrations=v["integrations"][:, j].sum(),
                peak=v["peak"][:, j].max(),
                seconds=seconds.sum(),
                ms_per_request=seconds.sum() * 1000 / len(x),
                **dist(tokens, "input_"),
                **dist(asked, "reads_"),
            )
        )
        for b, book in enumerate(v["books"]):
            s = slice(30 * b, 30 * (b + 1))
            books.append(
                dict(
                    method=k,
                    book=book,
                    reads=asked[s].sum(),
                    tokens=tokens[s].sum(),
                    original=original[s].sum(),
                    all_input=fees[s].sum(),
                    moved=changed[s].sum(),
                    unknown=unknown[s].sum(),
                    hits48=a[s, 0].sum(),
                    hits112=a[s, 1].sum(),
                    hits224=a[s, 2].sum(),
                    gained=gain[s].sum(),
                    lost=loss[s].sum(),
                    tests=v["tests"][s, j].sum(),
                    integrations=v["integrations"][s, j].sum(),
                    seconds=seconds[b],
                )
            )
        for reads in range(33):
            sel = asked == reads
            distribution.append(
                dict(
                    method=k,
                    reads=reads,
                    requests=sel.sum(),
                    tokens=tokens[sel].sum(),
                    moved=changed[sel].sum(),
                    hits=a[sel].sum(),
                    gained=gain[sel].sum(),
                    lost=loss[sel].sum(),
                )
            )
        if k not in SELECT:
            continue

        ix = SELECT.index(k)

        def column(name, idx=ix):
            return bounds[name][:, idx]

        for purchases, cost in (("required", "low"), ("short", "reduced"), ("best", "optimum")):
            check(np.array_equal(read_cost(column(purchases)), column(cost)))
        best, low, short = map(column, ("optimum", "low", "reduced"))
        check(((low <= best) & (best <= short) & (short <= tokens)).all())
        limits.append(
            dict(
                method=k,
                original=original.sum(),
                operational=tokens.sum(),
                forced=low.sum(),
                drop=short.sum(),
                minimum=best.sum(),
                min_reads=(column("best") >= 0).sum(),
                recoverable=tokens.sum() - best.sum(),
                ratio=best.sum() / original.sum(),
                floor=low.sum() / original.sum(),
                work_possible=int(2 * best.sum() <= original.sum()),
                already_minimal=(best == tokens).sum(),
                forced_exact=(low == best).sum(),
                drop_suboptimal=(best < short).sum(),
                nodes=column("nodes").sum(),
                edges=column("edges").sum(),
                peak=column("nodes").max(),
                tests=column("tests").sum(),
            )
        )
    return dict(summary=summary, books=books, limits=limits, stops=distribution)


def run(verify):
    check_seals(
        "VETO-REPORT-CODE",
        "VETO-BOUND",
        "VETO-BOUND-CODE",
        "VETO-GRADES",
        "VETO-MARKS-CODE",
        "GUTEN-TEST-ORDERS",
    )
    if verify:
        check_seals("VETO-REPORT")
    v = load()
    h = arrays(OUT / "veto-grades.npz")["hits"]
    bounds = arrays(OUT / "veto-minimum.npz")
    fees = arrays(OUT / "guten-test-orders.npz")["bill"][:, :, :, 0].reshape(1800, 32)
    for k, rows in grade_plan(v, h, bounds, fees, records("veto_clock")).items():
        name = "veto_" + k
        if not verify:
            check(not (RESULTS / (name + ".csv")).exists())
            write(name, rows)
        check(records(name) == [{key: str(a) for key, a in row.items()} for row in rows])
        print(name, len(rows))


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")
