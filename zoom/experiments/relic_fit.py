"""Fit a sentence forecast and a window-containment forecast away from all seven test novels."""

import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.data import CACHE, OUT, RESULTS
from src.literary import Novel

from .common import write
from .relic_data import books, gold, questions


def panel(name):
    t = pd.read_csv(RESULTS / "relic_inventory.csv")
    part = t[t.tag == name]
    indices = part.row.to_numpy()
    return indices, part.book.to_numpy()


def build(name):
    idx, group = panel(name)
    records = questions()
    novels = books()
    size = 80
    dst = CACHE / f"letters_{name}"
    if (CACHE / f"letters_{name}.npz").exists() and (CACHE / f"letters_{name}_x.npy").exists():
        return
    target = None
    audit = []
    before = time.perf_counter()
    for title in np.unique(group):
        rows = np.flatnonzero(group == title)
        j = idx[rows]
        assert all(records[h]["novel"] == title for h in j)
        start = time.perf_counter()
        book = Novel(novels[title])
        prepared = time.perf_counter()
        n = book.n
        step = min(24, max(2, 180000 // n))
        events = 0
        for base in range(0, len(j), step):
            batch = rows[base : base + step]
            pair = [(records[i]["before"], records[i]["after"]) for i in idx[batch]]
            v = book.inputs(pair, k=size)
            if target is None:
                target = np.lib.format.open_memmap(
                    str(dst) + "_x.npy", mode="w+", dtype="f", shape=(len(idx), size, v.x.shape[-1])
                )
                ids = np.zeros((len(idx), size), int)
                controls = np.zeros((len(idx), v.control.shape[1]), int)
                limit = np.zeros(len(idx), int)
                boundary = v.ordinary
            assert v.ordinary == boundary
            target[batch] = v.x
            limit[batch] = n
            ids[batch] = v.ids
            controls[batch] = v.control
            events += int((v.events[2] > 0).sum())
        elapsed = time.perf_counter() - prepared
        audit.append(
            dict(
                novel=title,
                n=len(rows),
                sentences=n,
                vocabulary=len(book.vocab),
                write_s=prepared - start,
                read_s=elapsed,
                read_ms=elapsed * 1000 / len(rows),
                event_density=events / (len(rows) * n),
            )
        )
        print(name, title, len(rows), n, round(time.perf_counter() - before, 1), flush=True)
        del book
    target.flush()
    np.savez(str(dst) + ".npz", rows=idx, n=limit, ids=ids, control=controls, boundary=boundary)
    write(f"letters_{name}_timing", audit)


class Panel:
    def __init__(self, name):
        with np.load(CACHE / f"letters_{name}.npz") as f:
            self.rows = f["rows"]
            self.n = f["n"]
            self.ids = f["ids"]
            self.control = f["control"]
            self.m = int(f["boundary"])
        self.x = np.load(CACHE / f"letters_{name}_x.npy", mmap_mode="r")
        self.name = name
        self.i = np.arange(len(self.rows))
        assert np.isfinite(self.x).all() and (self.ids < self.n[:, None]).all()
        y = gold()
        self.labels = [y[i] for i in self.rows]
        self.start = np.array([v["repaired"] for v in self.labels])
        self.end = self.start + np.array([v["count"] for v in self.labels])
        self.group = panel(name)[1]

    def outcome(self, centers, w):
        k = np.ndim(centers)
        shape = (len(centers),) + (1,) * (k - 1)
        n = self.n.reshape(shape)
        width = np.asarray(w)
        a = np.minimum(n - width, np.maximum(0, centers - width // 2))
        b = a + width
        begin = self.start.reshape(shape)
        end = self.end.reshape(shape)
        size = np.maximum(0, np.minimum(end, b) - np.maximum(begin, a))
        return (a <= begin) & (b >= end), size / (end - begin), 2 * size / (end - begin + width)


def fit():
    p = Panel("train")
    results = []
    for i, tag in enumerate(["center", "cover", "symmetric", "middle"]):
        if tag == "center":
            target = p.outcome(p.ids, 1)[1] > 0
        else:
            target = p.outcome(p.ids, 3 if tag == "middle" else 5)[0]
        x = p.x[:, :, : p.m] if tag == "symmetric" else p.x
        begin = time.perf_counter()
        model = CatBoostClassifier(
            iterations=430,
            depth=7,
            learning_rate=0.1,
            loss_function="Logloss",
            random_seed=7184 + i,
            thread_count=3,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x.reshape(-1, x.shape[-1]), target.reshape(-1).astype(int))
        dst = OUT / f"letters-{tag}.cbm"
        model.save_model(str(dst))
        results.append(
            dict(
                model=tag,
                n=len(p.ids),
                inputs=target.size,
                positive=target.sum(),
                ceiling=target.any(1).mean(),
                variables=x.shape[-1],
                time_s=time.perf_counter() - begin,
                bytes=dst.stat().st_size,
            )
        )
        print(results[-1], flush=True)
        write("letters_fit", results)


def score(p):
    tt = time.perf_counter()
    scores = {}
    for tag in ["center", "cover", "symmetric", "middle"]:
        model = CatBoostClassifier().load_model(str(OUT / f"letters-{tag}.cbm"))
        x = p.x[:, :, : p.m] if tag == "symmetric" else p.x
        scores[tag] = model.predict(
            x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=2
        ).reshape(p.ids.shape)
    print(p.name, "scores", round(time.perf_counter() - tt, 3), flush=True)
    np.savez_compressed(
        RESULTS / f"letters_{p.name}_scores.npz",
        ids=p.ids,
        control=p.control,
        rows=p.rows,
        **scores,
    )
    return scores


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        elif job.startswith("score_"):
            score(Panel(job[6:]))
        else:
            build(job)
