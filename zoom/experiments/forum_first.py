"""Price and evaluate all first-stage sources by themselves and in simple rank fusion."""

import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.nano_order import NAMES, check, measure

from .common import write
from .forum_cases import labels
from .forum_index import DEV, ORDER, TEST, VIEWS, combine, load, path
from .nano_rank import STATIC

CHANNELS = {
    **{k: (k,) for k in (*STATIC, "plain", "bge")},
    "static": STATIC,
    "hybrid": (*STATIC, "bge"),
    "plain_hybrid": (*STATIC, "plain"),
    "dense": ("lexical", "bge"),
    "dense_plain": ("lexical", "plain"),
}
COMPONENTS = ["load", "build", "query", "rank", "bytes"]


def grade(mat, view, invoice):
    truth = labels(mat)
    n = len(mat.qid)
    length = len(mat.did)
    with np.load(path(mat.task, view)) as st, np.load(path(mat.task, view, "dense")) as den:
        initial = {k: check(st[k], length) for k in (*STATIC, "static")}
        initial.update({k: check(den[k], length) for k in ("plain", "bge")})
    p = invoice.loc[(mat.task, view)]
    for name, keys in CHANNELS.items():
        bill = p.loc[list(keys), COMPONENTS].sum().to_dict()
        if len(keys) == 1:
            ids = initial[name]
            cost = 0
        else:
            now = clock()
            ids = combine([initial[x] for x in keys], length)
            cost = clock() - now
            if name == "static":
                np.testing.assert_array_equal(ids, initial[name])
                cost = float(p.loc["fusion", "rank"])
        y = measure(ids, truth)
        assert ids.shape == (n, 512) and y.shape == (n, len(NAMES))
        x = dict(zip(NAMES, y.mean(0), strict=True))
        first = np.array(
            [
                next((i + 1 for i, j in enumerate(row) if j in t), 513)
                for row, t in zip(ids.tolist(), truth, strict=True)
            ]
        )
        yield dict(
            task=mat.task,
            view=view,
            method=name,
            n=n,
            docs=length,
            **x,
            hit32=np.mean(first <= 32),
            hit512=np.mean(first <= 512),
            **bill,
            merge=cost,
            search=bill["query"] + bill["rank"] + cost,
        )


def summarize(table):
    measures = [*NAMES, "hit32", "hit512"]
    for part, tasks in (("dev", DEV), ("test", TEST), ("all", ORDER)):
        for (view, name), x in table[table.task.isin(tasks)].groupby(["view", "method"]):
            assert set(x.task) == set(tasks) and len(x) == len(tasks)
            row = (
                x[["n", "docs", "build", "search", "bytes", "query", "rank", "merge"]]
                .sum()
                .to_dict()
            )
            pooled = np.average(x[measures], axis=0, weights=x.n)
            macro = x[measures].mean().to_dict()
            yield dict(
                part=part,
                view=view,
                method=name,
                **macro,
                **row,
                **dict(zip(["pooled_" + key for key in measures], pooled, strict=True)),
            )


def run(phase):
    views = ("title",) if phase == "dev" else VIEWS
    tasks = DEV if phase == "dev" else ORDER
    invoice = (
        pd.concat([pd.read_csv(RESULTS / (p + ".csv")) for p in ("forum_index", "forum_dense")])
        .set_index(["task", "view", "method"])
        .sort_index()
    )
    tag = "forum_first" + ("_dev" if phase == "dev" else "")
    logs = []
    for task in tasks:
        material = load(task)
        for view in views:
            logs.extend(grade(material, view, invoice))
            print(task, view, len(logs), flush=True)
    write(tag + "_tasks", logs)
    if phase == "all":
        write(tag, list(summarize(pd.DataFrame(logs))))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("dev", "all"):
        raise ValueError("use dev or all")
    run(sys.argv[1])
