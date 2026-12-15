"""Train only on the designated 16 volumes, prepare independent forecasts for 512 addresses."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, OUT
from src.fragment_rank import marks
from src.origin_features import Material, first, sample

from .common import write
from .pivot_fit import Book
from .volume_data import gold, titles

HOME = CACHE / "origins"
SAVE = OUT / "origins"
LENGTH = 512
ROWS = 32
NAMES = ("independent", "hazard", "later", "given", "link")


def draw(j):
    if j not in titles("train"):
        raise ValueError("Models must be trained on the training titles")
    v = Book(j)
    loc, hit, _ = marks(gold(j), v.rank)
    rng = np.random.default_rng(3498 + j)
    a = {m: [] for m in ("independent", "hazard", "link")}
    for u, y in zip(loc, hit, strict=True):
        signals = Material.from_request(v.sample(u, LENGTH))
        i = first(y)
        k, w = sample(y, rng)
        a["independent"].append((signals.x[k], y[k], w))
        index = np.arange(min(len(y), i + 1))
        a["hazard"].append((signals.x[index], index == i, np.ones(len(index), "f")))
        use = k > i
        if not use.any():
            continue
        take = k[use]
        features = signals.inputs([i], "link", take)[0]
        a["link"].append((features, y[take], w[use]))
    return {m: tuple(np.concatenate(x) for x in zip(*v, strict=True)) for m, v in a.items()}


def file(name):
    if name not in NAMES:
        raise ValueError(name)
    return SAVE / (name + ".cbm")


def predict(model, x):
    return (
        model.predict(x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1)
        .reshape(x.shape[:-1])
        .astype("f")
    )


def pretrained(names=NAMES):
    return {k: CatBoostClassifier().load_model(str(file(k))) for k in names}


def fit():
    HOME.mkdir(exist_ok=True)
    SAVE.mkdir(exist_ok=True)
    data = []
    for j in titles("train"):
        t = time.perf_counter()
        block = draw(j)
        print(
            j,
            len(block["link"][1]),
            block["link"][1].sum(),
            round(time.perf_counter() - t, 3),
            flush=True,
        )
        data.append(block)
    rows = []
    d = data[0]["hazard"][0].shape[1]
    for k in NAMES:
        start = time.perf_counter()
        tag = k if k in data[0] else "link"
        x, y, w = (np.concatenate(g) for g in zip(*(u[tag] for u in data), strict=True))
        if k in ("later", "given"):
            x = np.ascontiguousarray(x[:, : d if k == "later" else d + 37])
        hazard = k == "hazard"
        cb = CatBoostClassifier(
            iterations=100 if hazard else 210,
            depth=4 if hazard else 6,
            learning_rate=0.075 if hazard else 0.085,
            border_count=96,
            l2_leaf_reg=6,
            random_seed=23831,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
        )
        cb.fit(x, y.astype("i"), sample_weight=w)
        cb.save_model(str(file(k)))
        row = dict(
            model=k,
            features=x.shape[1],
            samples=len(x),
            positives=y.sum(),
            mass=w.sum(),
            bytes=file(k).stat().st_size,
            seconds=time.perf_counter() - start,
        )
        print(row, flush=True)
        rows.append(row)
        del x
    write("origin_fit", rows)


def path(j):
    return HOME / f"forecasts-{j}.npz"


def forecasts(part, pilot=False):
    models = pretrained()
    records = []
    for j in titles(part)[: 1 if pilot else None]:
        start = time.perf_counter()
        book = Book(j)
        n = 5 if pilot else book.n
        values = {k: [] for k in NAMES}
        t0 = time.perf_counter()
        cost = np.zeros(len(NAMES) + 2)
        for u in range(n):
            t = time.perf_counter()
            a = Material.from_request(book.sample(u, LENGTH))
            cost[0] += time.perf_counter() - t
            for z, k in enumerate(NAMES[:3]):
                t = time.perf_counter()
                values[k].append(predict(models[k], a.x))
                cost[z + 1] += time.perf_counter() - t
            t = time.perf_counter()
            f = a.inputs(np.arange(ROWS))
            cost[4] += time.perf_counter() - t
            for z, k in enumerate(NAMES[3:]):
                t = time.perf_counter()
                x = f if k == "link" else f[:, :, : a.x.shape[1] + 37]
                y = predict(models[k], x)
                values[k].append(y)
                cost[z + 5] += time.perf_counter() - t
                if pilot:
                    for m in (1, 2, 7):
                        b = a.inputs(np.arange(m), k)
                        assert np.array_equal(b, x[:m])
                        assert np.array_equal(predict(models[k], b), y[:m])
        if pilot:
            print("pilot", j, n, cost, flush=True)
            return
        t1 = time.perf_counter()
        np.savez(
            path(j), ids=book.rank, prior=book.logits, **{k: np.stack(v) for k, v in values.items()}
        )
        row = dict(
            book=j,
            n=n,
            setup=t0 - start,
            **dict(zip(("input", *NAMES[:3], "pairs", *NAMES[3:]), cost, strict=True)),
            save=time.perf_counter() - t1,
            bytes=path(j).stat().st_size,
        )
        print(j, n, round(sum(cost), 3), flush=True)
        records.append(row)
    write(f"origin_cost_{part}", records)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "train":
            fit()
        elif job == "pilot":
            forecasts("val", True)
        elif job in ("val", "test"):
            forecasts(job)
        else:
            raise ValueError(job)
