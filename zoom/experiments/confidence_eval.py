"""Secondary stopping rules. Train on one article block, calibrate on the next."""

import numpy as np
from catboost import CatBoostClassifier

from src.confidence import decisions, prefix, resolve, scores, threshold, unsafe_max
from src.data import OUT

from .common import Trial, bootstrap, write


def fit():
    train = Trial("tune", 3072)
    x = np.stack([prefix(train.p, train.o, i) for i in range(1, 8)], axis=1)
    w = decisions(train.p, train.o)
    y = w[:, :-1] == w[:, -1:]
    model = CatBoostClassifier(
        iterations=100,
        depth=5,
        learning_rate=0.13,
        random_seed=452,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x.reshape(-1, x.shape[2]), y.ravel().astype(int))
    model.save_model(str(OUT / "exit.cbm"))
    return model


def groupings(t):
    rk = np.where(t.hit.max(axis=1) > 0, t.hit.argmax(axis=1), 8)
    return np.digitize(rk, [1, 4, 8])


def run():
    model = fit()
    cal = Trial("check", 3072)
    v = decisions(cal.p, cal.o)
    groups = groupings(cal)
    rows = []
    values = []
    ci = []
    for typ, net in [("margin", None), ("learned", model)]:
        c = scores(cal.p, cal.o, net)
        unsafe = unsafe_max(c, v)
        for risk in [0.005, 0.01, 0.025, 0.05, 0.1]:
            for strat in ["overall", "late", "groups"]:
                subsets = [np.ones(len(c), bool)]
                if strat == "late":
                    subsets.append(groups == 2)
                if strat == "groups":
                    subsets.extend(groups == k for k in range(4))
                tau = max(threshold(unsafe[m], risk) for m in subsets)
                w, n = resolve(c, v, tau)
                values.append(
                    dict(
                        score=typ,
                        alpha=risk,
                        protect=strat,
                        calibration="train_check",
                        cutoff=tau,
                        reads=n.mean(),
                        error=(w != v[:, -1]).mean(),
                        late_error=(w[groups == 2] != v[groups == 2, -1]).mean(),
                    )
                )
    write("calibration", values)
    import json

    selected = {
        k: float(
            next(
                v["cutoff"]
                for v in values
                if v["score"] == "margin" and v["protect"] == tag and v["alpha"] == alpha
            )
        )
        for k, tag, alpha in [("protect", "late", 0.025), ("calibrated", "overall", 0.01)]
    }
    (OUT / "cutoffs.json").write_text(json.dumps(selected, indent=2) + "\n")
    for split in ["test", "adv"]:
        t = Trial(split)
        grp = groupings(t)
        v = decisions(t.p, t.o)
        target = v[:, -1]
        late = grp == 2
        for typ, net in [("margin", None), ("learned", model)]:
            c = scores(t.p, t.o, net)
            unsafe = unsafe_max(c, v)
            for record in values:
                if record["score"] != typ:
                    continue
                risk = record["alpha"]
                mode = record["protect"]
                for scenario in ["transfer", "local_4fold"]:
                    if scenario == "transfer":
                        tau = record["cutoff"]
                    else:
                        # Diagnostic only. Locally recalibrate on disjoint articles. Reuses all test questions.
                        tau = np.empty((len(c), 1))
                        fold = t.cluster % 4
                        for z in range(4):
                            fitmask = fold != z
                            sub = [fitmask]
                            if mode == "late":
                                sub.append(fitmask & (grp == 2))
                            if mode == "groups":
                                sub.extend(fitmask & (grp == k) for k in range(4))
                            tau[fold == z] = max(threshold(unsafe[m], risk) for m in sub)
                    w, n = resolve(c, v, tau)
                    meta = dict(
                        split=split, score=typ, alpha=risk, protect=mode, calibration=scenario
                    )
                    rows.append(
                        dict(
                            **meta,
                            **t.measure(w, n),
                            error=(w != target).mean(),
                            late_n=late.sum(),
                            late_error=(w[late] != target[late]).mean(),
                            late_hit=t.hit[t.i, w][late].mean(),
                            late_work=n[late].mean(),
                            p95=np.quantile(n, 0.95),
                        )
                    )
                    for metric, arr in [("f1", t.f1), ("source", t.hit), ("grounded", t.support)]:
                        a, lower_ci, u = bootstrap(
                            arr[t.i, w] - arr[t.i, target], t.cluster, n=2500
                        )
                        ci.append(dict(**meta, metric=metric, delta=a, lo=lower_ci, hi=u))
    write("confidence", rows)
    write("confidence_paired", ci)
    for r in rows:
        if r["split"] == "test" and r["alpha"] in [0.01, 0.025] and r["protect"] != "groups":
            print(
                r["score"],
                r["alpha"],
                r["protect"],
                r["calibration"],
                *[
                    round(r[k], 4)
                    for k in ["reads", "f1", "hit", "error", "late_hit", "late_error"]
                ],
            )


if __name__ == "__main__":
    run()
