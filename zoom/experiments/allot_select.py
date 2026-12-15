"""Choose one monotone distribution and one scheduling rule on eight books."""

import json
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from src.allotment import interleave, invoice, solve
from src.arrival import cheap, prefix, prefix_targets
from src.data import OUT

from .allot_fit import LAWS, result
from .common import write
from .hop_data import titles
from .race_panel import Panel

CAPS = (256, 512, 1024, 1536)
POLICY = OUT / "allotment.json"
MODELS = (*LAWS, "blend", "mass", "posterior", "raw")
SCHEDULES = ("pooled", "early", "later", "density", "next")
DIRECT = ("density", "next")


class Session:
    def __init__(self, j):
        self.d = d = Panel(j)
        with np.load(result(j)) as f:
            self.order = f["order"]
            assert np.array_equal(self.order, prefix(d.prior, d.cost))
            self.data = {name: f[name] for name in LAWS}
        self.data["blend"] = (self.data["hazard"] + self.data["gain"]) * 0.5
        self.cost = np.take_along_axis(d.cost, self.order, axis=1)
        self.n = len(self.cost)
        self.supply = self.cost.cumsum(1)
        bits = np.take_along_axis(d.hit, self.order, axis=1)
        self.actual = prefix_targets(bits, d.required)

    def gain(self, source, share):
        if source in self.data or source == "oracle":
            x = self.actual if source == "oracle" else self.data[source]
            return x[:, :, 0] + share * x[:, :, 1]
        if source == "raw":
            c = np.take_along_axis(expit(self.d.prior.astype("d")), self.order, axis=1)
            return c.cumsum(1).clip(max=8)
        return cheap(self.d.prior, self.order, source)

    def policy(self, config, block=32, caps=CAPS, limit=4096, anchor=256):
        z = self.gain(config["source"], config["share"])
        method = config["plan"]
        return serve(self.cost, z, method, block, caps, limit, anchor)


def serve(cost, z, method, block=32, caps=CAPS, limit=4096, anchor=256):
    path = []
    for i in range(0, len(cost), block):
        c, v = cost[i : i + block], z[i : i + block]
        if method in ("fresh", "lock", "round"):
            dep = solve(
                c,
                v,
                caps,
                limit,
                anchor,
                lock=method == "lock",
                mode="round" if method == "round" else "core",
            )
        else:
            p = {"early": 512.0, "later": 1024.0}.get(method, 0.0)
            dep = interleave(c, v, caps, "pooled" if p else method, p, limit, anchor)
        path.append(dep)
    return np.concatenate(path)


def score(d, depth):
    allowed = d.d.subsets["primary"]
    actual = np.pad(d.actual, ((0, 0), (1, 0), (0, 0)))
    read = actual[np.arange(d.n)[:, None], depth]
    words = invoice(depth, d.cost)
    u = read[allowed]
    comp, frac = u.mean((0, 1))
    return dict(
        n=int(allowed.sum()),
        complete=comp,
        fraction=frac,
        reward=comp + 0.5 * frac,
        at1024=u[:, 2, 0].mean(),
        frac1024=u[:, 2, 1].mean(),
        words=words.mean(),
        empty=(words == 0).mean(),
    )


def main():
    report = []
    for j in titles("val"):
        s = Session(j)
        for name in MODELS:
            for share in [0.0, 0.5, 1.0] if name in s.data else [0.0]:
                for plan in SCHEDULES:
                    setting = dict(plan=plan, source=name, share=share)
                    start = time.perf_counter()
                    depth = s.policy(setting)
                    elapsed = time.perf_counter() - start
                    report.append(dict(**setting, book=j, **score(s, depth), seconds=elapsed))
        print(j, len(report), flush=True)
    t = pd.DataFrame(report)
    group = ["plan", "source", "share"]
    agg = t.groupby(group, as_index=False)[
        ["complete", "fraction", "reward", "at1024", "frac1024", "words", "empty", "seconds"]
    ].mean()
    agg = agg.sort_values(
        ["reward", "complete", "empty", "plan", "source", "share"],
        ascending=[False, False, True, True, True, True],
    )
    write("allot_validation", agg.to_dict("records"))

    def best(plans=SCHEDULES, models=MODELS):
        subset = agg[agg.plan.isin(plans) & agg.source.isin(models)]
        return subset[group].to_dict("records")[0]

    choice = {"selected": best(), "integrated": best(SCHEDULES[:3]), "direct": best(DIRECT)}
    for m in SCHEDULES:
        choice["plan_" + m] = best([m])
    for m in MODELS:
        choice["model_" + m] = best(SCHEDULES[:3], [m])
    POLICY.write_text(json.dumps(choice, sort_keys=True, indent=2) + "\n")
    print(choice, flush=True)
    print(agg.drop_duplicates("plan").round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
