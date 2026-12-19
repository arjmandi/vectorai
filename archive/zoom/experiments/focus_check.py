"""Separate full-precision selection for shrinking a frozen verifier while it reads."""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import torch

from src.data import CACHE, OUT, RESULTS, squad
from src.focus_path import Focus, pack
from src.focus_run import verify
from src.paid_spans import WIDTHS, single
from src.queue_reader import width_input
from src.selective import proposed

from .action_fit import Model
from .clip_qa import Set
from .common import score, write
from .focus_cpu import Reference, compare
from .hard_batch import groups
from .paid_parity import parameters
from .value_data import archive

DECISION = OUT / "focus.json"
BATCH = 32


def candidates():
    result = {"uncut": Focus()}
    for w in (16, 24, 32, 48, 64):
        result[f"narrow_{w}"] = Focus((0,), ((w,),), False, "narrow")
    for t in (2, 4, 6, 8, 10):
        for size in (24, 32, 48, 64):
            result[f"keep_{t}_{size}"] = Focus((t,), ((size,),))
        for mode in ("peak", "center", "drop"):
            result[f"{mode}_{t}_32"] = Focus(
                (t,), ((32,),), mode != "drop", mode if mode != "drop" else "joint"
            )
    menu = (16, 24, 32, 48, 64, 96, 128, 384)
    for t in (3, 6, 9):
        for p in (0.0005, 0.003):
            result[f"price_{t}_{p}"] = Focus((t,), (menu,), price=p)
        for floor in (0.95, 0.99):
            result[f"safe_{t}_{floor}"] = Focus((t,), (menu,), price=1.2, minimum=(floor,))
    for a, b in ((2, 6), (4, 8), (6, 10)):
        for hi, lo in ((48, 24), (64, 32)):
            result[f"path_{a}_{b}_{hi}"] = Focus((a, b), ((hi,), (lo,)))
        result[f"variable_{a}_{b}"] = Focus((a, b), (menu, menu), price=0.002, minimum=(0.99, 0.92))
    return result


class Ordered:
    def __init__(self, cap=128, split="check", take=None):
        with np.load(archive(split, "input")) as f:
            a = dict(f)
        panel = Set(split, "main")
        self.panel = panel
        self.data = squad(split)
        self.cap = cap
        blocks = groups(a, split)
        if take:
            blocks = blocks[:take]
        use = np.concatenate(blocks)
        self.rows = rows = a["rows"][use]
        np.testing.assert_array_equal(a["rows"], panel.rows)
        self.docs = panel.ids[rows]
        self.head = a["head"][use]
        order, self.scores = proposed(a["prior"][use], self.head, 2.0)
        self.order = order
        self.earlier = a["prior"][use] + 2.0 * self.head[:, :, 2]
        self.prior = a["prior"][use]
        self.first = []
        self.batches = []
        cursor = 0
        cfg = parameters()[f"single_{cap}"]
        model = Model("single")
        for b in blocks:
            vv = {key: x[b] for key, x in a.items()}
            t, cheap = single(vv, model, cfg)
            self.first.extend(cheap)
            i, j = np.nonzero(t)
            assert len(i) > 0
            work, logs = [], []
            for k, loc in zip(i, j, strict=True):
                row = vv["rows"][k]
                doc = panel.ids[row, loc]
                q = panel.query[panel.qp[row] : panel.qp[row + 1]]
                words = panel.doc[panel.dp[doc] : panel.dp[doc + 1]]
                p = row * 8 + loc
                raw = panel.x[panel.pos[p] : panel.pos[p + 1]].astype("f")
                work.append(width_input(q, words, loc, WIDTHS[t[k, loc] - 1], raw))
                logs.append(raw)
            self.batches.append((cursor + i, j, t[i, j], work, logs))
            cursor += len(b)
        i, j, w = [np.concatenate([t[k] for t in self.batches]) for k in range(3)]
        self.pos = i, j, w
        self.first = np.array(self.first)
        with np.load(archive(split, "paid")) as f:
            self.expect = f["replies"][use[i], j, w - 1, :5]

    def evaluate(self, net, rule):
        start = time.perf_counter()
        meter = Counter()
        spans = []
        retained = []
        for _, _, _, work, logs in self.batches:
            s, v = verify(work, logs, rule, net, BATCH, meter, records=True)
            spans.append(s)
            retained.append(v)
        seen = np.concatenate(retained)
        answers = np.concatenate(spans)
        elapsed = time.perf_counter() - start
        i, j, w = self.pos
        assert np.array_equal(answers[:, 0], j)
        v = np.full(self.earlier.shape, -np.inf)
        v[i, j] = self.earlier[i, j] + 1.5 * (
            answers[:, 3].astype(float) - 0.5 * answers[:, 4].astype(float)
        )
        index = np.arange(len(v))
        col = np.take_along_axis(v, self.order, axis=1).argmax(1)
        rank = np.where(np.isfinite(v.max(1)), self.order[index, col], self.first)
        h = self.head[:, :, :2].astype(int).copy()
        h[i, j] = answers[:, 1:3].astype(int)
        docs = self.docs[index, rank]
        a, b = h[index, rank].T
        left = self.panel.addresses[self.panel.dp[docs] + a, 0]
        right = self.panel.addresses[self.panel.dp[docs] + b - 1, 1]
        quotes = [
            self.data.docs[d][lo:hi].strip() for d, lo, hi in zip(docs, left, right, strict=True)
        ]
        em, f1 = np.array(
            [score(s, self.data.refs[m]) for s, m in zip(quotes, self.rows, strict=True)]
        ).T
        truth = self.data.labels[self.rows]
        hit = truth == docs
        late = (truth[:, None] == self.docs[:, 3:]).any(1)
        hard = (truth[:, None] == np.take_along_axis(self.docs, self.order, axis=1)[:, 3:]).any(1)
        check = self.panel.dp[self.docs[i, j]]
        ret = np.column_stack(
            [
                self.panel.addresses[check + answers[:, 1].astype(int), 0],
                self.panel.addresses[check + answers[:, 2].astype(int) - 1, 1],
                answers[:, 3:],
            ]
        )
        for name in ("measured", "captured"):
            meter[name] += 0
        assert meter["pairs"] == len(i)
        value = meter["linear"] + 2 * meter["dots"] / 384
        summary = dict(
            n=len(v),
            em=em.mean(),
            f1=f1.mean(),
            hit=hit.mean(),
            hard=hard.sum(),
            hard_f1=f1[hard].mean() if hard.any() else -1,
            late=late.sum(),
            late_f1=f1[late].mean() if late.any() else -1,
            **meter,
            proxy=value,
            seconds=elapsed,
        )
        return (
            summary,
            seen,
            answers[:, 1:3],
            ret,
            np.column_stack([docs, left, right, em, f1, hit]),
        )


@torch.inference_mode()
def audit():
    from transformers import AutoModelForQuestionAnswering

    table = Ordered(take=1)
    net = Reference()
    public = AutoModelForQuestionAnswering.from_pretrained(
        CACHE / "reader", local_files_only=True
    ).eval()
    _, _, _, work, logs = table.batches[0]
    by = np.argsort([len(r[0]) for r in work], kind="stable")
    rows = []
    for slot in (0, 1, 2, 3):
        part = by[slot * 16 : slot * 16 + 16]
        selected = [work[j] for j in part]
        z = [logs[j] for j in part]
        straight = pack(selected, z, Focus())
        gap = compare(public, straight, net(straight, False))
        probes = []
        for name in ("keep_2_24", "keep_6_48", "keep_10_32", "path_4_8_64", "variable_2_6"):
            rule = candidates()[name]
            layout = pack(selected, z, rule)
            probes = []
            net(layout, True, probes)
            rows.extend([dict(slot=slot, n=len(part), api=gap, name=name, **w) for w in probes])
    write("focus_audit", rows)
    a = pd.DataFrame(rows)
    print(a[["api", "cut_max", "flow_max", "end_max", "mass", "moved"]].max(), flush=True)
    assert (
        a.api.max() < 5e-5
        and a.cut_max.max() < 2e-5
        and a.flow_max.max() < 5e-9
        and a.end_max.max() < 5e-10
    )


def run(trial, cap=128, plan=None, split="check", limit=None):
    batch = Ordered(cap, split, limit)
    net = Reference()
    if plan is None:
        plan = candidates()
    i, j, w = batch.pos
    source = batch.docs[i, j] == batch.data.labels[batch.rows[i]]
    results = []
    detail = {}
    earlier = None
    for name, r in plan.items():
        stats, seen, out, ret, final = batch.evaluate(net, r)
        if earlier is None:
            assert name == "uncut"
            earlier = out
            direct = final
            ref = stats["proxy"]
            delta = abs(batch.expect - ret)
            print("initial", delta.max(0), (delta[:, :2] > 0).any(1).sum(), flush=True)
            if (delta[:, :2] > 0).any(1).mean() > 0.001:
                raise ValueError("Check original orders")
        still = (seen[:, 0] <= earlier[:, 0]) & (seen[:, 1] >= earlier[:, 1])
        match = (out == earlier).all(1)
        if np.any(~still & match):
            raise ArithmeticError("A removed quotation was retained")
        row = dict(
            name=name,
            cap=cap,
            split=split,
            **stats,
            work=stats["proxy"] / ref,
            earlier_possible=still.mean(),
            correct_possible=still[source].mean(),
            altered_visible=(still & ~match).mean(),
            correct_altered_visible=(still & ~match)[source].mean(),
            changed_ordered=(~match).mean(),
            changed_final=(final[:, :3] != direct[:, :3]).any(1).mean(),
        )
        results.append(row)
        detail[name] = final
        print(
            name,
            *[
                round(row[t], 5)
                for t in ("f1", "hit", "work", "correct_possible", "changed_final", "seconds")
            ],
            flush=True,
        )
        write(trial, results)
    np.savez_compressed(RESULTS / (trial + ".npz"), rows=batch.rows, **detail)


def choose():
    table = pd.read_csv(RESULTS / "focus_check.csv")
    plan = candidates()
    assert set(table.name) == set(plan)
    ref = table[table.name == "uncut"].iloc[0]
    short = table[table.name != "uncut"].copy()
    short["direct"] = short.name.str.startswith(("peak", "center", "narrow", "drop"))
    short["joint"] = ~short.direct
    short["score"] = short.f1 + 0.25 * short.hit
    schedule = {}
    choices = []

    def select(group, z, floor, hitfloor):
        ok = z[(z.f1 >= ref.f1 - floor) & (z.hit >= ref.hit - hitfloor)]
        if ok.empty:
            winner = (
                z[z.work <= 0.9]
                .sort_values(["score", "work", "name"], ascending=[False, True, True])
                .iloc[0]
            )
        else:
            winner = ok.sort_values(["work", "score", "name"], ascending=[True, False, True]).iloc[
                0
            ]
        schedule[group] = plan[winner["name"]]
        choices.append(
            dict(
                group=group,
                floor=floor,
                hitfloor=hitfloor,
                passed=not ok.empty,
                name=winner["name"],
                work=winner.work,
                f1=winner.f1,
                hit=winner.hit,
            )
        )

    for title, fa, fb in (("primary", 0.0035, 0.0025), ("half", 0.005, 0.005), ("one", 0.01, 0.01)):
        select(title, short[short.joint], fa, fb)
    select("direct", short[short.direct], 0.0035, 0.0025)
    w = schedule["primary"]
    peak = tuple((u[0],) for u in w.widths)
    # A variable primary also receives a deterministic peak control at its median menu choice.
    if any(len(x) > 1 for x in w.widths):
        peak = tuple((u[(len(u) - 1) // 2],) for u in w.widths)
    schedule["peak"] = replace(w, method="peak", widths=peak)
    schedule["drop"] = replace(w, bridge=False)
    schedule["narrow"] = replace(
        w, bridge=False, method="narrow", at=(0,), widths=(w.widths[-1],), minimum=w.minimum[-1:]
    )
    write("focus_selection", choices)
    export = {k: asdict(v) for k, v in schedule.items()}
    DECISION.write_text(json.dumps(export, indent=2, sort_keys=True) + "\n")
    print(pd.DataFrame(choices).to_string(index=False), flush=True)


def selected():
    return {k: Focus(**v) for k, v in json.loads(DECISION.read_bytes()).items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("audit", "pilot", "check", "choose", "transfer", "adv"))
    z = p.parse_args()
    torch.set_num_threads(2)
    if z.mode == "audit":
        audit()
    elif z.mode == "pilot":
        options = candidates()
        names = ("uncut", "keep_6_32", "path_2_6_48", "variable_6_10", "peak_4_32", "narrow_32")
        run("focus_pilot", plan={k: options[k] for k in names}, limit=1)
    elif z.mode == "check":
        run("focus_check")
    elif z.mode == "transfer":
        run("focus_check_transfer", 96, {"uncut": Focus(), **selected()})
    elif z.mode == "adv":
        run("focus_adv", 128, {"uncut": Focus(), **selected()}, "adv")
    else:
        choose()
