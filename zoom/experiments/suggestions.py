"""Training and evaluation for the approximate reading list behind an exact first answer."""

import json
import sys
from itertools import product

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.read import LENGTH, NULL, SCORE
from src.suggestions import complete, descriptors, mask, predict, reading

from .common import Trial, bootstrap, write

CONFIG = OUT / "suggestions.json"
MODEL = OUT / "suggestions.cbm"
BASE = json.loads((OUT / "bounded.json").read_text())["two-1.7"]


def choose(t):
    return complete(t.p, t.o, BASE)


def select():
    x = Trial("tune", 3072)
    w, n, _ = choose(x)
    best, f = descriptors(x.p, x.o, n, BASE)
    assert np.array_equal(w, best)
    remaining = np.arange(x.p.shape[1])[None, :] != w[:, None]
    net = CatBoostClassifier(
        iterations=96,
        learning_rate=0.087,
        depth=4,
        verbose=False,
        allow_writing_files=False,
        random_seed=145,
        thread_count=2,
    )
    net.fit(f[remaining], x.hit[remaining])
    net.save_model(str(MODEL))
    t = Trial("check", 3072)
    w, n, _ = choose(t)
    rows = []

    def add(mode, u, strength, fallback):
        hit = np.maximum.accumulate(np.take_along_axis(t.hit, u, 1), axis=1)
        assert np.array_equal(w, u[:, 0])
        rows.append(
            dict(
                mode=mode,
                strength=strength,
                fallback=fallback,
                hit3=hit[:, 2].mean(),
                hit5=hit[:, 4].mean(),
                avg=hit[:, [2, 4]].mean(),
            )
        )

    for r, q in product(
        (0, 0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2), np.linspace(0, -BASE["limit"], 65)
    ):
        add("fixed", reading(t.p, t.o, n, BASE, r, q), r, q)
    fixed = max(rows, key=lambda a: a["avg"])
    add("trained", predict(t.p, t.o, n, BASE, net), 0, 0)
    choice = max(rows, key=lambda a: a["avg"])
    CONFIG.write_text(json.dumps(dict(choice=choice, fixed=fixed, base=BASE), indent=2) + "\n")
    write("suggestions_select", rows)
    print(fixed, choice, flush=True)


def evaluate(split):
    t = Trial(split)
    w, depth, y = choose(t)
    net = CatBoostClassifier().load_model(str(MODEL))
    settings = json.loads(CONFIG.read_bytes())
    h = settings["fixed"]
    d = t.p.shape[1]
    obs = t.o.copy()
    known = mask(t.p.shape, depth)
    obs[~known] = np.nan
    full = np.argsort(-(t.p + y), axis=1, kind="stable")
    assert np.array_equal(w, full[:, 0])
    records = {
        "prior": (np.argsort(-t.p, axis=1, kind="stable"), np.ones(len(t.p), int)),
        "full": (full, np.full(len(t.p), d)),
        "prior_tail": (reading(t.p, obs, depth, BASE, 0, 0), depth),
        "fixed": (reading(t.p, obs, depth, BASE, h["strength"], h["fallback"]), depth),
        "trained": (predict(t.p, obs, depth, BASE, net), depth),
    }
    raw = t.o[:, :, SCORE] - 0.5 * t.o[:, :, NULL]
    for k in (1, 2, 3, 4, 5, 8):
        for label, delta in (("prefix", y), ("direct", 1.5 * raw)):
            order = np.argsort(-(t.p[:, :k] + delta[:, :k]), axis=1, kind="stable")
            z = np.column_stack([order, np.tile(np.arange(k, d), (len(order), 1))])
            records[f"{label}{k}"] = (z, np.full(len(t.p), k))
    rows = []
    stat = []
    ref = np.maximum.accumulate(np.take_along_axis(t.hit, full, 1), axis=1)
    groups = {
        "all": np.ones(len(t.p), bool),
        "late": (t.hit[:, 3:].sum(1) > 0),
        "miss": t.hit[t.i, w] == 0,
    }
    for tag, (order, n) in records.items():
        assert np.equal(np.sort(order, axis=1), np.arange(d)).all()
        found = np.maximum.accumulate(np.take_along_axis(t.hit, order, 1), axis=1)
        opened = mask(t.p.shape, n)
        count = (t.o[:, :, LENGTH] * opened).sum(1)
        assert opened[t.i, order[:, 0]].all()
        for subset, index in groups.items():
            a = order[index, 0]
            r = t.i[index]
            m = dict(
                policy=tag,
                subset=subset,
                n=len(r),
                reads=n[r].mean(),
                tokens=count[r].mean(),
                em=t.em[r, a].mean(),
                f1=t.f1[r, a].mean(),
                grounded=t.support[r, a].mean(),
                hit1=found[r, 0].mean(),
                hit3=found[r, 2].mean(),
                hit5=found[r, 4].mean(),
                hit8=found[r, 7].mean(),
                answer_changed=(w[r] != a).mean(),
                quality=(found[r, 2].mean() + found[r, 4].mean()) / 2,
            )
            for k in (3, 5):
                m[f"set_changed{k}"] = (
                    (np.sort(order[r, :k], axis=1) != np.sort(full[r, :k], axis=1)).any(1).mean()
                )
                z = found[r, k - 1] - ref[r, k - 1]
                mean, lo, hi = bootstrap(z, t.cluster[r])
                stat.append(
                    dict(
                        policy=tag,
                        subset=subset,
                        depth=k,
                        n=len(r),
                        better=int((z > 0).sum()),
                        worse=int((z < 0).sum()),
                        difference=mean,
                        lo=lo,
                        hi=hi,
                        passes=lo > -0.01,
                    )
                )
            rows.append(m)
            if subset == "all" and tag in (
                "prior",
                "full",
                "prior_tail",
                "fixed",
                "trained",
                "direct2",
                "direct4",
            ):
                print(
                    split,
                    tag,
                    *(round(m[x], 5) for x in ("reads", "f1", "hit1", "hit3", "hit5")),
                    flush=True,
                )
    write(f"suggestions_{split}", rows)
    write(f"suggestions_{split}_differences", stat)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        else:
            evaluate(job)
