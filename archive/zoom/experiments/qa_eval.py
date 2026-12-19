"""Fixed, adaptive and counterfactual readers on identical source collections."""

import numpy as np

from src.data import RESULTS
from src.flow import penalty, replay
from src.read import LENGTH, NULL, SCORE, TRUNC

from .common import Trial, bootstrap, hull, write


def assess(
    split="test", model="reader", n=0, null=0.5, scale=1.5, centers=(12.0, 14.0, 16.0), rankers=True
):
    t = Trial(split, n, model)
    stats = []
    records = {}

    def add(name, family, winner, depth, trial=t):
        dep = np.broadcast_to(depth, winner.shape)
        v = trial.measure(winner, dep)
        use = np.arange(8)[None, :] < dep[:, None]
        stats.append(
            dict(
                method=name,
                family=family,
                **v,
                p95=np.quantile(dep, 0.95),
                one=float((dep == 1).mean()),
                tail=float((dep == 8).mean()),
                selected_trunc=float(trial.o[trial.i, winner, TRUNC].mean()),
                tokens=float(np.mean((trial.o[:, :, LENGTH] * use).sum(1))),
            )
        )
        records[name] = np.column_stack(
            [
                dep,
                trial.em[trial.i, winner],
                trial.f1[trial.i, winner],
                trial.hit[trial.i, winner],
                trial.support[trial.i, winner],
                winner,
            ]
        )

    raw = t.o[:, :, SCORE] - null * t.o[:, :, NULL]
    base = t.p + scale * raw
    stage = np.stack([base[:, :i].argmax(1) for i in range(1, 9)], axis=1)
    for k in range(1, 9):
        add("fixed" + str(k), "fixed", stage[:, k - 1], k)
        add("raw" + str(k), "raw", raw[:, :k].argmax(1), k)
    for label, center in zip(["fast", "balanced", "quality"], centers, strict=True):
        ll = penalty(t.o, scale, center, null)
        w, depth = replay(t.p, ll)
        add(label, "event", w, depth)
        # Exhaustive endpoint, plus all direct, fixed-work prefixes using the very same scores.
        for k in range(1, 9):
            add(label + str(k), "bounded_fixed", (t.p + ll)[:, :k].argmax(1), k)
        assert np.array_equal(records[label][:, 1:], records[label + "8"][:, 1:])
    for cutoff in np.arange(2, 20.1, 0.5):
        seen = np.maximum.accumulate(raw, axis=1)
        nseen = 1 + (seen[:, :-1] < cutoff).sum(1)
        add("confidence" + str(cutoff), "confidence", stage[t.i, nseen - 1], nseen)
        if cutoff == 14 and model == "reader":
            add(
                "confidence14-capped",
                "confidence_capped",
                (
                    np.where(
                        np.arange(8)[None, :] < nseen[:, None],
                        t.p + penalty(t.o, scale, 14, null),
                        -np.inf,
                    )
                ).argmax(1),
                nseen,
            )
    for gap in [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]:
        cut = t.p[:, :-1] - t.p[:, 1:] >= gap
        first = 1 + np.column_stack([cut, np.ones(len(cut), bool)]).argmax(1)
        add("gap" + str(gap), "prior_gap", stage[t.i, first - 1], first)
        for k in [3, 5, 8]:
            dep = np.where(t.p[:, 0] - t.p[:, 1] > gap, 1, k)
            add(f"margin{k}_{gap}", "margin", stage[t.i, dep - 1], dep)
    if rankers:
        for alg in ["bm", "bge", "hybrid"]:
            o = Trial(split, n, model, rank=alg)
            r = o.o[:, :, SCORE] - null * o.o[:, :, NULL]
            for k in range(1, 9):
                add(alg + str(k), "standard", r[:, :k].argmax(1), k, o)
                z = r[:, :k] - np.log(np.arange(k) + 1) * 1.5
                add(alg + "_rr" + str(k), "standard", z.argmax(1), k, o)

    def summarize(label, control, vs, work):
        ref = records[label]
        result = []
        for j, metric in enumerate(["depth", "em", "f1", "hit", "grounded"]):
            a, lower_ci, u = bootstrap(ref[:, j] - vs[:, j], t.cluster)
            result.append(
                dict(
                    policy=label,
                    control=control,
                    metric=metric,
                    reads=work,
                    delta=a,
                    lower=lower_ci,
                    upper=u,
                )
            )
        return result

    intervals = []
    trace = []
    for label in ("fast", "balanced", "quality"):
        for other in ["fixed1", "fixed2", "fixed3", "fixed4", "fixed6", "fixed8", label + "8"]:
            intervals += summarize(label, other, records[other], records[other][:, 0].mean())
        budget = records[label][:, 0].mean()
        for key, families in [
            ("fixed_hull", {"fixed", "standard", "bounded_fixed", "raw"}),
            ("confidence_hull", {"confidence", "margin", "prior_gap", "fixed"}),
            ("margin_hull", {"margin", "prior_gap", "fixed"}),
        ]:
            rows = [r for r in stats if r["family"] in families]
            v, i, j, p = hull([r["reads"] for r in rows], [r["grounded"] for r in rows], budget)
            a, b = rows[i]["method"], rows[j]["method"]
            print(label, key, round(budget, 4), round(v, 5), a, b, round(p, 4), flush=True)
            trace.append(
                dict(
                    policy=label,
                    budget=budget,
                    family=key,
                    left=a,
                    right=b,
                    left_weight=p,
                    grounded=v,
                )
            )
            intervals += summarize(label, key, p * records[a] + (1 - p) * records[b], budget)
        rng = np.random.default_rng(42)
        ll = penalty(t.o, scale, centers[["fast", "balanced", "quality"].index(label)], null)
        w = np.stack([(t.p + ll)[:, :k].argmax(1) for k in range(1, 9)], axis=1)
        shuffled = np.array(
            [
                t.support[t.i, w[t.i, rng.permutation(records[label][:, 0].astype(int)) - 1]].mean()
                for _ in range(500)
            ]
        )
        trace.append(
            dict(
                policy=label,
                budget=budget,
                family="permute500",
                left="same distribution",
                right="random reassignment",
                left_weight="",
                grounded=shuffled.mean(),
            )
        )
    strata = []
    for i, desc in enumerate(["top", "ranks2-4", "ranks5-8", "absent"]):
        rank = np.where(t.hit.max(axis=1) > 0, t.hit.argmax(axis=1), 8)
        m = [rank == 0, (rank >= 1) & (rank <= 3), (rank >= 4) & (rank <= 7), rank == 8][i]
        for name in [
            "fast",
            "balanced",
            "quality",
            "fixed1",
            "fixed2",
            "fixed4",
            "fixed8",
            "confidence14.0",
        ]:
            if m.any():
                v = records[name][m]
                strata.append(
                    dict(
                        group=desc,
                        policy=name,
                        n=len(v),
                        reads=v[:, 0].mean(),
                        f1=v[:, 2].mean(),
                        hit=v[:, 3].mean(),
                        grounded=v[:, 4].mean(),
                    )
                )
    tag = f"{split}_{model}"
    for suffix, data in [
        ("policies", stats),
        ("differences", intervals),
        ("hull", trace),
        ("strata", strata),
    ]:
        write(f"{tag}_{suffix}", data)
    np.savez_compressed(
        RESULTS / (tag + "_decisions.npz"),
        cluster=t.cluster,
        rows=t.rows,
        columns=["depth", "em", "f1", "hit", "grounded", "winner"],
        **{
            k: v.astype("f")
            for k, v in records.items()
            if not k.startswith(("gap", "margin", "confidence")) or k == "confidence14.0"
        },
    )
    for r in stats:
        if r["method"] in [
            "fixed1",
            "fixed2",
            "fixed4",
            "fixed8",
            "fast",
            "balanced",
            "quality",
            "confidence14.0",
        ]:
            print(
                r["method"],
                *[round(r[k], 4) for k in ["reads", "f1", "hit", "grounded", "one", "tail"]],
            )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] != "test":
        assess(sys.argv[1], n=3072, rankers=False)
    else:
        assess()
