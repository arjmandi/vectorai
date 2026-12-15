"""Accuracy-constrained selection under the same ordered set. The test panel never enters this command."""

import json
import sys
from dataclasses import asdict
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.contest_reader import SEQUENTIAL, Block, Forecasts, Policy
from src.data import OUT
from src.paid_spans import Ledger, single

from .action_fit import Model
from .common import write
from .contest_fit import read
from .hard_batch import groups
from .paid_parity import parameters
from .value_read import PICK, Calls, models

PRICES = (
    0.0,
    0.0025,
    0.005,
    0.01,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.125,
    0.15,
    0.175,
    0.2,
    0.225,
    0.25,
    0.3,
    0.35,
    0.4,
    0.5,
    0.65,
    0.8,
    1.0,
)
MARGINS = (
    0.0,
    0.025,
    0.05,
    0.1,
    0.2,
    0.3,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    14.0,
    20.0,
)
LIMITS = {"exact": (0, 0), "primary": (0.0035, 0.0025), "one": (0.01, 0.01)}
PLAN = OUT / "contest.json"


def space():
    yield Policy("full")
    yield Policy("prior")
    yield Policy("stop")
    for p in PRICES:
        for method in ("optimal", "one"):
            for partial in (0.0, 0.5):
                yield Policy(method, p, 16, partial)
        for method in SEQUENTIAL:
            yield Policy(method, p)
        for end in ("stop", "raw"):
            yield Policy("prob", p, end=end)
    for p in MARGINS:
        for method in ("gap", "rate"):
            for end in ("stop", "raw"):
                yield Policy(method, p, end=end)


def orders(calls, parts, cap):
    tree = Model("single")
    settings = parameters()["single_" + str(cap)]
    result = np.zeros((calls.n, 8), "i")
    index = np.full(calls.n, -1, "i")
    for s in parts:
        a = {k: v[s] for k, v in calls.a.items()}
        result[s], index[s] = single(a, tree, settings)
    assert np.all(index >= 0)
    return result, index


def nets():
    return read(), models(json.loads(PICK.read_bytes())["chosen"])


class Panel:
    def __init__(self, calls, cap, predictors):
        self.x = calls
        self.cap = cap
        self.blocks = groups(calls.a, calls.split)
        t, cheap = orders(calls, self.blocks, cap)
        self.t, self.cheap = t, cheap
        self.f = Forecasts.from_inputs(calls.a, t, *predictors)
        self.block = Block(calls.a, t, cheap, self.f)
        self.cover = (t > 0).sum(1)
        self.cols = np.arange(calls.n)
        self.ref, self.gold, _, _ = self.run(Policy("full"))
        self.charge = self.gold.tokens.copy()
        self.address = np.column_stack([self.gold.rank, self.gold.left, self.gold.right])

    def run(self, key, screen=True):
        x = self.x

        def read(i, j, w):
            replies = x.raw[i, j, w - 1]
            return replies[:, :5], replies[:, 6].astype("i")

        h = Ledger(x.a, self.cap, read)

        def ask(t):
            h.purchase(t)
            return h.reply

        r = self.block.read(key, ask, screen)
        ans = h.finish(x.a, r.rank, r.width)
        assert np.array_equal(h.order, np.where(r.steps, self.t, 0))
        score = x.outcome(r.rank, r.width)
        return score, ans, r, h

    def record(self, key, screen=True):
        a = clock()
        s, ans, r, _ = self.run(key, screen)
        elapsed = clock() - a
        x = self.x
        outcome = np.column_stack([ans.rank, ans.left, ans.right])
        changed = (outcome != self.address).any(1)
        stats = r.stats.sum(0)
        step = r.steps.max(1)
        per = [step[j].max() for j in self.blocks]
        if (ans.tokens > self.charge).any():
            raise ValueError("Exceeded planned call")
        base = dict(
            name=key.name,
            **asdict(key),
            cap=self.cap,
            n=x.n,
            em=s[:, 0].mean(),
            f1=s[:, 1].mean(),
            hit=s[:, 2].mean(),
            supported=s[:, 3].mean(),
            score=(s[:, 1] + 0.25 * s[:, 2]).mean(),
            changed=changed.mean(),
            calls=ans.visits.mean(),
            zero=(ans.visits == 0).mean(),
            tokens=ans.tokens.mean(),
            work=ans.tokens.sum() / self.charge.sum(),
            rounds=np.mean(per),
            maximum=max(per),
            remaining=(step > 1).mean(),
            fallback=(self.cover > 4).sum() if key.method in ("adaptive", "flat") else 0,
            validated=int(np.isfinite(r.value[:, 0]).sum()),
            nodes=stats[0],
            probes=stats[1],
            pruned=stats[2],
            seconds=elapsed,
        )
        for label, mask in [
            ("late", x.late),
            ("hard", x.hard),
            ("solo", self.cover == 1),
            ("multiple", self.cover > 1),
        ]:
            base[label] = mask.sum()
            for j, metric in [(1, "f1"), (2, "hit")]:
                base[label + "_" + metric] = s[mask, j].mean() if mask.any() else np.nan
        return base, dict(
            score=s,
            changed=changed,
            steps=r.steps,
            rank=r.rank,
            width=r.width,
            reads=ans.visits,
            tokens=ans.tokens,
            quote=outcome,
        )


def subsets(t):
    return {
        "all": t,
        "exact_teacher": t[(t.method == "optimal") & (t.partial == 0)],
        "like_teacher": t[t.method == "optimal"],
        "one_teacher": t[t.method == "one"],
        "independent_teacher": t[t.method == "prob"],
        "confidence": t[t.method.isin(["gap", "rate"])],
        "direct": t[t.method.isin(["gap", "rate", "prob", "independent", "batch"])],
        "reward": t[t.method.isin(SEQUENTIAL)],
        **{k: t[t.method == k] for k in SEQUENTIAL},
    }


def select(table):
    full = table[table.method == "full"].iloc[0]
    rows = []
    for group, q in subsets(table).items():
        for label, (f, h) in LIMITS.items():
            success = q[(q.f1 + f >= full.f1 - 1e-12) & (q.hit + h >= full.hit - 1e-12)]
            if len(success):
                best = success.sort_values(
                    ["tokens", "score", "rounds", "name"], ascending=[True, False, True, True]
                ).iloc[0]
            else:
                best = q.sort_values(["score", "name"], ascending=[False, True]).iloc[0]
            rows.append(dict(group=group, limit=label, eligible=len(success), **best.to_dict()))
    return rows


def run(smoke=False):
    a = Panel(Calls("check"), 128, nets())
    print("full", a.ref.mean(0), a.charge.sum(), np.bincount(a.cover), flush=True)
    data = []
    options = list(space())
    if smoke:
        options = options[:15] + options[-4:] + [Policy("adaptive", 0.1)]
    for j, key in enumerate(options):
        row, out = a.record(key)
        if key.method == "adaptive":
            v, other = a.record(key, False)
            for k in out:
                np.testing.assert_array_equal(out[k], other[k])
            row["unpruned"] = v["seconds"]
            row["unpruned_nodes"] = v["nodes"]
        else:
            row.update(unpruned=0.0, unpruned_nodes=0)
        data.append(row)
        if j % 30 == 0:
            print(key.name, j, round(row["f1"], 5), round(row["work"], 5), flush=True)
        if not smoke and (j % 50 == 0 or j + 1 == len(options)):
            write("contest_check", data)
    if smoke:
        return
    selected = select(pd.DataFrame(data))
    write("contest_selected", selected)
    links = {
        "full": Policy("full").name,
        "prior": Policy("prior").name,
        "stop": Policy("stop").name,
    }
    for r in selected:
        links[r["group"] + "_" + r["limit"]] = r["name"] if r["eligible"] else links["full"]
        if r["limit"] == "primary":
            print(
                r["group"],
                r["eligible"],
                r["name"],
                round(r["work"], 4),
                round(r["f1"], 5),
                flush=True,
            )
    specs = {k.name: asdict(k) for k in options if k.name in links.values()}
    PLAN.write_text(json.dumps(dict(plan=links, policies=specs), indent=2, sort_keys=True) + "\n")


def chosen():
    f = json.loads(PLAN.read_bytes())
    policies = {k: Policy(**item) for k, item in f["policies"].items()}
    assert all(v.name == k for k, v in policies.items())
    return f["plan"], policies


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("smoke", "select")
        run(job == "smoke")
