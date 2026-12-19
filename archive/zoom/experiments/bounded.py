"""Exploratory: limit the negative influence of one verifier and compare honest adaptive controls."""

import itertools
import json
import sys

import numpy as np

from src.data import OUT
from src.flow import penalty, replay
from src.read import NULL, SCORE

from .common import Trial, bootstrap, hull, write


def policies(t, setting=None):
    raw = t.o[:, :, SCORE] - 0.5 * t.o[:, :, NULL]
    s = t.p + 1.5 * raw
    gaps = t.p[:, 0] - t.p[:, 1]
    direct = np.stack([s[:, :i].argmax(1) for i in range(1, 9)], axis=1)
    maxlog = np.maximum.accumulate(raw, axis=1)

    def fixed(n):
        return direct[t.i, n - 1], n

    if setting is not None:
        which = setting["kind"]
        if which == "two":
            ll = penalty(t.o, setting["scale"], setting["center"], setting["null"])
            return replay(t.p, np.maximum(-setting["limit"], ll))
        if which == "dual":
            n = 1 + (maxlog[:, :-1] < setting["conf"]).sum(1)
            n = np.where(gaps >= setting["gap"], 1, np.minimum(n, setting["maxdepth"]))
            return fixed(n)
        if which == "gap":
            n = np.where(gaps >= setting["gap"], 1, setting["maxdepth"])
            return fixed(n)
    out = []

    def add(cfg, w, n):
        out.append(dict(**cfg, **t.measure(w, n)))

    for rate, c, null in itertools.product(
        [0.5, 1, 1.5, 2, 3], [8, 10, 11, 12, 13, 14, 15, 16], [0.0, 0.5, 1.0]
    ):
        ll = penalty(t.o, rate, c, null)
        for limit in [1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 30]:
            w, n = replay(t.p, np.maximum(-limit, ll))
            add(dict(kind="two", scale=rate, center=c, null=null, limit=limit), w, n)
    for k, g in itertools.product(
        [2, 3, 4, 5, 6, 7, 8], [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 15, 100]
    ):
        w, n = fixed(np.where(gaps >= g, 1, k))
        add(dict(kind="gap", gap=g, maxdepth=k), w, n)
        for c in [0, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]:
            n = 1 + (maxlog[:, :-1] < c).sum(1)
            w, n = fixed(np.where(gaps >= g, 1, np.minimum(n, k)))
            add(dict(kind="dual", gap=g, maxdepth=k, conf=c), w, n)
    return out


def select():
    cfg = {}
    rows = []
    for split in ["tune", "check"]:
        t = Trial(split, 3072)
        r = policies(t)
        rows.append(r)
    for typ in ["two", "dual", "gap"]:
        for budget in [1.35, 1.5, 1.7, 2.0, 2.5, 3.0]:
            eligible = [
                (i, (a["grounded"] + b["grounded"]) / 2)
                for i, (a, b) in enumerate(zip(*rows, strict=True))
                if a["kind"] == typ and max(a["reads"], b["reads"]) <= budget
            ]
            best = max(eligible, key=lambda v: v[1])
            v = rows[-1][best[0]]
            tag = f"{typ}-{budget}"
            cfg[tag] = {
                k: x for k, x in v.items() if k not in ["grounded", "n", "reads", "hit", "f1", "em"]
            }
            print(tag, cfg[tag], round(best[1], 5), round(v["reads"], 3))
    (OUT / "bounded.json").write_text(json.dumps(cfg, indent=2) + "\n")


def evaluate(split="test"):
    t = Trial(split, 0 if split in ("test", "adv") else 3072)
    settings = json.loads((OUT / "bounded.json").read_text())
    rows = []
    g = {}
    for name, cfg in settings.items():
        w, n = policies(t, cfg)
        g[name] = t.support[t.i, w]
        rows.append(
            dict(
                policy=name,
                kind=cfg["kind"],
                **t.measure(w, n),
                one=float((n == 1).mean()),
                tail=float((n == 8).mean()),
                p95=float(np.quantile(n, 0.95)),
            )
        )
    print(
        [(r["policy"], round(r["reads"], 3), round(r["f1"], 4), round(r["hit"], 4)) for r in rows]
    )
    write("bounded_" + split, rows)
    diffs = []
    for r in rows:
        if r["kind"] != "two":
            continue
        for kind in ["dual", "gap"]:
            pool = [x for x in rows if x["kind"] == kind]
            pool.append(dict(policy="fixed1", reads=1, grounded=t.support[:, 0].mean()))
            g["fixed1"] = t.support[:, 0]
            v, i, j, p = hull([x["reads"] for x in pool], [x["grounded"] for x in pool], r["reads"])
            x, y = pool[i]["policy"], pool[j]["policy"]
            a, lower_ci, u = bootstrap(g[r["policy"]] - p * g[x] - (1 - p) * g[y], t.cluster)
            diffs.append(
                dict(
                    name=r["policy"],
                    kind=kind,
                    left=x,
                    right=y,
                    w=p,
                    estimated=a,
                    lo=lower_ci,
                    hi=u,
                )
            )
    write("bounded_diffs_" + split, diffs)


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
    else:
        evaluate(sys.argv[1])
