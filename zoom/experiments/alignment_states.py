"""Fitted, direct whole-sentence controls without the latent reference field."""

import argparse
import time

import numpy as np
import orjson
from catboost import CatBoostRegressor
from rapidfuzz.distance import LCSseq

from src.alignment_graph import Graph, fill, order
from src.edit_features import membership, predict_arrays
from src.overview import tokens
from src.quotations import make_lens

from .alignment_inputs import AREA
from .common import write
from .edit_build import features
from .edit_data import FIT
from .ladder_data import ROOT

VARIANTS = ("point", "centered")
LENSES = ("soft", "hard", "attention", "rich", "flow")


def addresses(doc, sites):
    starts = np.r_[0, (doc.group.length + 1).cumsum()[:-1]]
    return tuple(int(q) for i in sites for q in range(starts[i], starts[i] + doc.group.length[i]))


def bills(doc, obs):
    budget = make_lens()
    m = np.mean([obs.predictions[key] for key in LENSES], axis=0)
    goals = budget.goals(doc.group, m)
    starts = np.r_[0, (doc.group.length + 1).cumsum()[:-1]]
    amount = []
    for g in goals:
        a = np.r_[0.0, np.cumsum(g.site)]
        b = np.r_[0.0, np.cumsum(g.edge)]
        ends = starts + doc.group.length
        amount.append(a[ends] - a[starts] + b[ends - 1] - b[starts] - g.aim.fee)
    return np.stack(amount, 1), np.array([g.aim.target for g in goals])


def descriptors(doc, obs, graph):
    unit, offset = bills(doc, obs)
    aligned = obs.labels(doc.group)
    pred = predict_arrays(obs)
    all_features = []
    for j, m in enumerate(graph.masks):
        word = m[:, aligned]
        s = (m @ unit[:, j]) / (offset[j] + m @ doc.group.length)
        x, _ = membership(word, j, obs, doc.group, aligned, pred)
        all_features.append(np.column_stack([s, x]).astype("f"))
    return all_features


def fitting_graph(doc, obs):
    local = obs.sentence[:, 7:10].astype("d")
    n = len(local)
    cost = doc.group.length
    amount, time = bills(doc, obs)
    opening = amount / (cost[:, None] + time[None, :])
    first = [(j,) for j in range(n) if cost[j] <= 48] or [()]
    seeds = []
    for top in [local[:, 0], opening[:, 0], local[:, 1], opening[:, 1]]:
        seeds.extend(
            [(int(j),) for j in order(np.where(cost <= 48, top, -np.inf))[:3] if cost[j] <= 48]
        )
    mids = {}
    last = {}

    def add(pool, a, signal, limit):
        p = fill(a, order(signal), cost, limit)
        if p is not None:
            pool[p] = None

    for p in ((), *dict.fromkeys(seeds)):
        for f in (local[:, 1], opening[:, 1], amount[:, 1] / cost, local[:, 2]):
            add(mids, p, f, 112)
        if p:
            add(mids, p, local[:, 1] - 0.02 * np.abs(np.arange(n) - p[0]), 98)
    if not any(set(a) <= set(b) for b in mids for a in first):
        mids[first[0]] = None
    for i, b in enumerate(mids):
        add(last, b, local[:, 2], 224)
        add(last, b, amount[:, 2] / cost**0.87, 224)
        if i % 2 == 0:
            add(last, b, opening[:, 2], 183)
    return Graph.build([first, list(mids), list(last)], n)


def output(k):
    return AREA / f"whole-train-{k}.npz"


def params(mode, k):
    return AREA / f"whole-{mode}-{k}.cbm"


def prepare():
    rows = [[] for _ in range(3)]
    y = [[] for _ in range(3)]
    ptr = [[] for _ in range(3)]
    stats = []
    start = time.perf_counter()
    for part in FIT:
        targets = orjson.loads((ROOT / f"train-{part}.json").read_bytes())
        for doc, obs in features(part):
            r = targets[doc.i]
            if doc.identifier != r["id"]:
                raise ArithmeticError("Wrong target")
            g = fitting_graph(doc, obs)
            xs = descriptors(doc, obs, g)
            units = [tokens(w) for w in doc.sentences]
            for j, menu in enumerate(g.levels):
                label = tokens(r["targets"][j])
                rows[j].append(xs[j])
                ptr[j].append(len(menu))
                for sel in menu:
                    a = [s for k in sel for s in units[k]]
                    y[j].append(2 * LCSseq.similarity(a, label) / max(1, len(a) + len(label)))
        print(part, list(map(len, y)), round(time.perf_counter() - start, 3), flush=True)
    for k in range(3):
        data = np.vstack(rows[k])
        np.savez(output(k), ptr=np.r_[0, np.cumsum(ptr[k])], x=data, y=np.asarray(y[k]))
        stats.append(
            dict(
                level=k,
                articles=len(ptr[k]),
                options=len(y[k]),
                columns=data.shape[1],
                bytes=data.nbytes,
            )
        )
    write("alignment_states", stats)


def train():
    rows = []
    for j in range(3):
        with np.load(output(j)) as r:
            x, y, ptr = r["x"], r["y"], r["ptr"]
        for mode in VARIANTS:
            start = time.perf_counter()
            if mode == "centered":
                for a, b in zip(ptr, ptr[1:], strict=False):
                    x[a:b] -= x[a:b].mean(0)
                    y[a:b] -= y[a:b].mean()
            net = CatBoostRegressor(
                iterations=210,
                depth=6,
                border_count=72,
                learning_rate=0.087,
                l2_leaf_reg=6.0,
                random_seed=53401,
                thread_count=2,
                verbose=False,
                allow_writing_files=False,
            )
            weight = np.repeat(1.0 / np.diff(ptr), np.diff(ptr)) * len(x) / (len(ptr) - 1)
            net.fit(x, y, sample_weight=weight)
            net.save_model(str(params(mode, j)))
            rows.append(
                dict(
                    mode=mode,
                    level=j,
                    states=len(x),
                    columns=x.shape[1],
                    seconds=time.perf_counter() - start,
                    bytes=params(mode, j).stat().st_size,
                )
            )
            print(rows[-1], flush=True)
            write("alignment_states_fit", rows)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("task", choices=["prepare", "train"])
    if arg.parse_args().task == "prepare":
        prepare()
    else:
        train()
