"""Reconcile unchanged-table certificates with independent half-precision service runs."""

import csv
import json
import sys
from types import SimpleNamespace

import numpy as np

from src.confidence import decisions, resolve, scores
from src.data import CACHE, OUT, RESULTS, squad
from src.flow import penalty, replay
from src.read import END, START

from .bounded import policies
from .candidates import get
from .common import bootstrap, write


def expected(tag, b, obs):
    x = SimpleNamespace(o=obs, p=b, i=np.arange(len(b)))
    if tag.startswith("fixed"):
        k = int(tag.removeprefix("fixed"))
        return decisions(b, obs)[:, k - 1], np.full(len(b), k)
    if tag in ["balanced", "fast", "quality"]:
        return replay(b, penalty(obs, 1.5, {"balanced": 14, "fast": 12, "quality": 16}[tag], 0.5))
    if tag in ["protect", "calibrated"]:
        return resolve(
            scores(b, obs), decisions(b, obs), json.loads((OUT / "cutoffs.json").read_text())[tag]
        )
    return policies(x, json.loads((OUT / "bounded.json").read_text())[tag])


def check(name):
    d = squad("test")
    with (RESULTS / f"{name}.csv").open() as f:
        summary = {row["policy"]: row for row in csv.DictReader(f)}
    with (RESULTS / f"{name}_blocks.csv").open() as f:
        blocks = list(csv.DictReader(f))
    archive = np.load(RESULTS / (name + "_decisions.npz"))
    matrix = {k: archive[k] for k in summary}
    base = matrix["fixed8"] if "fixed8" in matrix else matrix["fixed4"]
    ix = base[:, 0].astype(int)
    assert len({d.queries[i] for i in ix}) == len(ix)
    groups = d.cluster[ix]
    controls = [
        k
        for k in matrix
        if not k.startswith(("split-", "wide-"))
        and (k.startswith(("fixed", "gap-", "dual-")) or k in ["protect", "calibrated"])
    ]
    rank = np.load(CACHE / "test-rank.npz")
    ids = rank["prior"][ix, :8]
    b = rank["b"][ix, :8]
    i = np.arange(len(b))
    obs = get("test", "reader", ix, ids)
    hits = ids == d.labels[ix, None]
    late = hits[:, 4:].any(1)
    records = []
    reconcile = []
    timing = []
    for tag, a in matrix.items():
        assert np.array_equal(ix, a[:, 0])
        assert np.array_equal(a[:, 3], d.labels[ix] == a[:, 7])
        assert np.all(a[:, 4] == a[:, 2] * a[:, 3])
        if not tag.startswith(("lex", "split-", "short-")):
            w, n = expected(tag.removeprefix("wide-"), b, obs)
            xt = a[:, 7] == ids[i, w]
            same = xt & (a[:, 8] == obs[i, w, START]) & (a[:, 9] == obs[i, w, END])
            same_first = a[:, 7] == ids[i, a[:, 6].astype(int) - 1]
            reconcile.append(
                dict(
                    policy=tag,
                    n=len(ix),
                    identical_support=int(xt.sum()),
                    identical_span_address=int(same.sum()),
                    same_count=int((a[:, 5] == n).sum()),
                    id_same_at_served_rank=int(same_first.sum()),
                    late=int(late.sum()),
                    late_hit=a[late, 3].mean(),
                )
            )
        for control in controls:
            z = matrix[control]
            for col, stat in [(2, "f1"), (3, "hit"), (4, "grounded")]:
                x, lower_ci, h = bootstrap(a[:, col] - z[:, col], groups)
                records.append(
                    dict(
                        policy=tag,
                        control=control,
                        metric=stat,
                        difference=x,
                        lo=lower_ci,
                        hi=h,
                        passes_1pp_lower=lower_ci >= -0.01,
                    )
                )

            def tt(k):
                return np.array([float(r["seconds"]) for r in blocks if r["method"] == k])

            def bt(k):
                return float(summary[k]["build_s"])

            tx = tt(tag)
            ty = tt(control)
            assert len(tx) == len(ty)
            sample = np.random.default_rng(550).integers(len(tx), size=(4000, len(tx)))
            gain = (ty[sample].sum(1) + bt(control)) / (tx[sample].sum(1) + bt(tag))
            lo, hi = np.quantile(gain, [0.025, 0.975])
            timing.append(
                dict(
                    policy=tag,
                    control=control,
                    price_ratio=(ty.sum() + bt(control)) / (tx.sum() + bt(tag)),
                    lo=lo,
                    hi=hi,
                    service_ratio=ty.sum() / tx.sum(),
                    build=bt(tag),
                    tokens_ratio=z[:, 10].sum() / a[:, 10].sum(),
                    reads_ratio=z[:, 5].sum() / a[:, 5].sum(),
                )
            )
    write(name + "_quality", records)
    write(name + "_time", timing)
    if reconcile:
        write(name + "_replay", reconcile)
    if "fixed8" not in summary:
        return
    # This frontier is intentionally test-informed. The quality floor uses the
    # same full reader as the earlier trial. The controls include cheap routes.
    frontier = []
    for name2, allowed in [
        ("direct", controls),
        ("fixed", [k for k in controls if k.startswith("fixed")]),
        ("any", list(matrix)),
    ]:
        for tolerance in [0.0, 0.01]:
            eligible = [
                k
                for k in allowed
                if np.all(matrix[k][:, 2:4].mean(0) >= base[:, 2:4].mean(0) - tolerance - 1.0e-12)
            ]
            if not eligible:
                continue
            cheap = min(eligible, key=lambda k: float(summary[k]["total_s"]))
            for tag, a in matrix.items():
                target_ok = np.all(a[:, 2:4].mean(0) >= base[:, 2:4].mean(0) - tolerance - 1.0e-12)
                ratio = float(summary[cheap]["total_s"]) / float(summary[tag]["total_s"])
                frontier.append(
                    dict(
                        set=name2,
                        tolerance=tolerance,
                        competitor=cheap,
                        policy=tag,
                        passes_quality=target_ok,
                        total_ratio=ratio,
                        success=target_ok and ratio >= 2,
                    )
                )
    if frontier:
        write(name + "_frontier", frontier)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        check(s)
