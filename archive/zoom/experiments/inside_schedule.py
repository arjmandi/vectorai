"""Choose on validation orders only. Terminal decisions can never see unbought continuations."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from src.data import OUT
from src.inside_route import candidates, price

from .common import score, write
from .focus_check import Ordered
from .inside_data import Data
from .inside_paths import HOME, methods, shifted
from .inside_score import name, readings

FILE = OUT / "inside" / "routes.json"


class Scores:
    def __init__(self, x):
        self.x = x
        self.i, self.j, _ = x.pos
        self.docs = x.docs[self.i, self.j]
        self.indices = np.arange(len(x.rows))
        self.asked = np.bincount(self.i, minlength=len(x.rows)) > 0
        self.hit = x.data.labels[x.rows, None] == x.docs
        self.right = self.hit[self.i, self.j]
        self.predicted = x.head[self.i, self.j, :2].astype(int)
        self.cached = []
        for i, j in enumerate(x.first):
            a, b = x.head[i, j, :2].astype(int)
            self.cached.append(self.grade(i, x.docs[i, j], a, b))
        self.cached = np.asarray(self.cached)
        self.late = self.hit[:, 3:].any(1)
        self.hard = np.take_along_axis(self.hit, x.order, axis=1)[:, 3:].any(1)
        self.loc = np.zeros_like(x.docs)
        self.loc[self.i, self.j] = np.arange(len(self.i))

    def grade(self, i, doc, start, end):
        d = self.x.panel.dp[doc]
        bounds = self.x.panel.addresses
        text = self.x.data.docs[doc][bounds[d + start, 0] : bounds[d + end - 1, 1]].strip()
        em, f1 = score(text, self.x.data.refs[self.x.rows[i]])
        return [doc, start, end, em, f1, self.x.data.labels[self.x.rows[i]] == doc]

    def materialize(self, raw):
        assert np.array_equal(raw[:, 0], self.j)
        grade = np.array(
            [
                self.grade(i, doc, a, b)
                for i, doc, (a, b) in zip(self.i, self.docs, raw[:, 1:3].astype(int), strict=True)
            ]
        )
        strength = raw[:, 3].astype("d") - 0.5 * raw[:, 4].astype("d")
        return np.column_stack([grade, self.x.earlier[self.i, self.j] + 1.5 * strength])

    def collapse(self, items):
        matrix = np.full(self.x.docs.shape, -np.inf)
        matrix[self.i, self.j] = items[:, 6]
        winner = np.take_along_axis(matrix, self.x.order, axis=1).argmax(1)
        j = self.x.order[self.indices, winner]
        take = self.loc[self.indices, j]
        y = items[take, :6].copy()
        y[~self.asked] = self.cached[~self.asked]
        return y

    def summary(self, input, ref):
        out = self.collapse(input)
        return dict(
            n=len(out),
            em=out[:, 3].mean(),
            f1=out[:, 4].mean(),
            hit=out[:, 5].mean(),
            supported=(out[:, 4] * out[:, 5]).mean(),
            late_f1=out[self.late, 4].mean(),
            hard_f1=out[self.hard, 4].mean(),
            changed=np.any(out[:, :3] != ref[:, :3], axis=1).mean(),
            answer_change=np.any(input[:, :3] != self.full[:, :3], axis=1).mean(),
        )


def collect(pilot=False):
    data = Data("check")
    order = Ordered(128)
    scores = Scores(order)
    path = HOME / "paths"
    if pilot:
        baseline = shifted(readings(data, data.label)[0], data.orig, data.address)
        n = len(baseline)
        old = dict(raw=baseline, cost=np.full((n, 12), 1200.0), before=np.full(n, 100))
    else:
        with np.load(path / "uncut.npz") as f:
            old = dict(f)
    scores.full = scores.materialize(old["raw"])
    reference = scores.collapse(scores.full)
    full_cost = old["cost"].sum()
    initial = dict(
        arm="uncut",
        layer=12,
        kind="full",
        epoch=0,
        width=0,
        family="full",
        way="never",
        threshold=0,
        gap=0,
        exited=0.0,
        work=1.0,
        correct_exited=0.0,
        **scores.summary(scores.full, reference),
    )
    rows = [initial]
    options = [(4, "address", 0, (32,))] if pilot else methods()
    for k, kind, epoch, widths in options:
        key = name(k, kind, epoch)
        y = data.prior if pilot else np.load(HOME / f"guess-{key}.npy")
        raw = shifted(readings(data, y)[0], data.orig, data.address)
        early = scores.materialize(raw)
        for width in (0, *widths):
            if width and not pilot:
                with np.load(path / f"{key}_{width}.npz") as f:
                    table = dict(f)
            else:
                table = old
            fixed, remainder = price(table["cost"], k, table["before"])
            late = scores.materialize(table["raw"])
            for gate in candidates():
                if width == 0 and gate.way == "never" or width and gate.way == "always":
                    continue
                mask = gate.decide(raw, scores.predicted)
                items = np.where(mask[:, None], early, late)
                amount = fixed.sum() + remainder[~mask].sum()
                row = dict(
                    arm=f"{key}_{width}_{gate.way}_{gate.threshold:g}_{gate.gap:g}",
                    layer=k,
                    kind=kind,
                    epoch=epoch,
                    width=width,
                    family="exit" if width == 0 else ("cut" if gate.way == "never" else "both"),
                    **asdict(gate),
                    exited=mask.mean(),
                    work=amount / full_cost,
                    correct_exited=mask[scores.right].mean(),
                    **scores.summary(items, reference),
                )
                rows.append(row)
        print(key, len(rows), flush=True)
    return rows


def select(rows):
    a = pd.DataFrame(rows)
    ref = a.iloc[0]
    z = a[(a.family != "full") & (a.work < 1)].copy()
    z["score"] = z.f1 + 0.25 * z.hit
    active = {}
    output = []
    order = []
    for label, q, h in (("primary", 0.0035, 0.0025), ("strict", 0.0, 0.0), ("one", 0.01, 0.01)):
        for group in ("all", "cut", "exit", "both", "flow", "input", "token", "joint"):
            if group == "all":
                pool = z
            else:
                pool = z[(z.family == group) | (z.kind == group)]
            if not len(pool):
                continue
            feasible = pool[(pool.f1 >= ref.f1 - q) & (pool.hit >= ref.hit - h)]
            if len(feasible):
                v = feasible.sort_values(
                    ["work", "score", "arm"], ascending=[True, False, True]
                ).iloc[0]
            else:
                v = pool.sort_values(["score", "work", "arm"], ascending=[False, True, True]).iloc[
                    0
                ]
            specs = ["layer", "kind", "epoch", "width", "way", "threshold", "gap"]
            cfg = v[specs].to_dict()
            tag = f"{label}_{group}"
            active[tag] = cfg
            output.append(
                dict(tag=tag, passes=bool(len(feasible)), f1_cost=q, hit_cost=h, **v.to_dict())
            )
            if v.arm not in order:
                order.append(v.arm)
    return output, active


def run():
    rows = collect()
    chosen, plan = select(rows)
    write("inside_schedules", rows)
    write("inside_selected", chosen)
    FILE.write_text(json.dumps(plan, sort_keys=True, indent=2) + "\n")
    print(
        pd.DataFrame(chosen)[["tag", "passes", "arm", "exited", "work", "f1", "hit"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
