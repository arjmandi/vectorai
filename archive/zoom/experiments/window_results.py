"""Separate book macro quality and one-off solver costs. Never mix fitted and hindsight."""

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .window_address import CAP
from .window_grade import FILE, NAMES

DIFFS = (
    ("share_nested", "share_center"),
    ("share_nested", "share_free"),
    ("share_nested", "inclusion_nested"),
    ("share_nested", "tree_nested"),
    ("share_nested", "bm_nested"),
    ("share_nested", "bm_512_nested"),
    ("share_nested", "match_content_minimax"),
    ("share_nested", "term_content_nested"),
    ("match_all_minimax", "match_all_independent"),
    ("match_content_minimax", "match_content_independent"),
    ("match_all_minimax", "term_all_nested"),
    ("match_content_minimax", "term_content_nested"),
    ("match_all_minimax", "match_content_minimax"),
    ("ceiling_share", "ceiling_nested"),
    ("ceiling_separate", "ceiling_share"),
    ("ceiling_share", "share_nested"),
    ("separate", "share_nested"),
    ("separate", "ceiling_share"),
    ("ceiling_separate", "separate"),
)


def join(ids, x, weight=1):
    return np.stack([x[ids == v].mean(0) for v in np.unique(ids)]) * weight


def draws(n):
    return np.random.default_rng(9736).multinomial(n, [1.0 / n] * n, 5000)


def quality():
    with np.load(FILE) as f:
        ids = f["book"]
        need = f["required"][:, None, None]
        mask = f["eligible"]
        totals = f["scores"].astype(float)
        charge = f["words"].astype(float)
        if not np.array_equal(f["names"], NAMES) or not np.array_equal(f["limits"], CAP):
            raise ArithmeticError("Unexpected method order")
    size = len(ids)
    data = dict(
        fraction=totals / need,
        complete=1.0 * (totals == need),
        any=1.0 * (totals > 0),
        found=totals,
        words=charge,
        fill=charge / CAP,
    )
    by_title = []
    results = []
    compare = []
    for group, active in (
        ("primary", mask),
        ("all", np.ones(size, bool)),
        ("two", mask & (need[:, 0, 0] == 2)),
        ("three", mask & (need[:, 0, 0] == 3)),
        ("four", mask & (need[:, 0, 0] == 4)),
    ):
        if not np.any(active):
            continue
        uid = ids[active]
        titles = np.unique(uid)
        n = len(titles)
        v = {}
        for label, x in data.items():
            batch = x[active]
            v[label] = np.concatenate((batch, batch.mean(2, keepdims=True)), axis=2)
        macro = {metric: join(uid, a) for metric, a in v.items()}
        labels = [*CAP, 0]
        for j, b in enumerate(labels):
            for m, method in enumerate(NAMES):
                who = dict(group=group, limit=b, method=method)
                if group == "primary":
                    for k, t in enumerate(titles):
                        by_title.append(
                            dict(
                                **who,
                                book=t,
                                n=(uid == t).sum(),
                                **{metric: a[k, m, j] for metric, a in macro.items()},
                            )
                        )
                results.append(
                    dict(
                        **who,
                        n=len(uid),
                        books=n,
                        **{metric: a[:, m, j].mean() for metric, a in macro.items()},
                        **{"micro_" + metric: a[:, m, j].mean() for metric, a in v.items()},
                    )
                )
        weights = draws(n) / n
        for label in ("fraction", "complete"):
            for m, control in DIFFS:
                a = macro[label]
                delta = a[:, NAMES.index(m)] - a[:, NAMES.index(control)]
                lower, upper = np.quantile(weights @ delta, (0.025, 0.975), axis=0)
                for k, limit in enumerate(labels):
                    compare.append(
                        dict(
                            group=group,
                            limit=limit,
                            metric=label,
                            method=m,
                            control=control,
                            n=len(uid),
                            books=n,
                            point=delta[:, k].mean(),
                            lo=lower[k],
                            hi=upper[k],
                            up=(delta[:, k] > 1e-14).sum(),
                            down=(delta[:, k] < -1e-14).sum(),
                        )
                    )
    write("window_evidence", results)
    write("window_titles", by_title)
    write("window_effect", compare)
    print("summaries", len(results), len(compare))


def timing():
    records = []
    data = pd.read_csv(RESULTS / "window_address.csv")
    if len(data) != 1953 * 7 or data.duplicated(["book", "index", "method"]).any():
        raise ValueError("Check timings")
    for method, s in data.groupby("method"):
        clock = s.groupby("book")[["ns", "ns_dense"]].sum()
        w = draws(len(clock))
        low, high = np.quantile(
            (w @ clock.ns_dense.to_numpy()) / (w @ clock.ns.to_numpy()), (0.025, 0.975)
        )
        records.append(
            dict(
                method=method,
                n=len(s),
                books=len(clock),
                items=s["items"].mean(),
                events=s.events.mean(),
                retained=s.states.mean(),
                dense=s.dense.mean(),
                compression=s.dense.sum() / s.states.sum(),
                table=s.table.mean(),
                table_dense=s.table_dense.mean(),
                table_max=s.table.max(),
                dense_max=s.table_dense.max(),
                sparse_s=s.ns.sum() / 1e9,
                dense_s=s.ns_dense.sum() / 1e9,
                ratio=s.ns_dense.sum() / s.ns.sum(),
                lo=low,
                hi=high,
                wins=(s.ns_dense > s.ns).sum(),
                prep_inclusion_s=s.law.sum() / 1e9,
                gap=(s.free - s.value).mean(),
                incompatible=(s.value + 1e-10 < s.free).sum(),
                fixed_bound=4e-12 * s["items"].max(),
            )
        )
    write("window_timing", records)
    print("timed", len(data), "pairs")


if __name__ == "__main__":
    quality()
    timing()
