"""Train directed conditionals on known pivots. Never supply one to a deployed ranker."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, OUT
from src.fragment_rank import marks
from src.library_route import Gate, posterior, quantity
from src.pivot_terms import Relation, Request, pack

from .common import write
from .fragment_design import cache
from .library_route import GATE
from .path_design import read
from .race_data import Volume
from .volume_data import BASE, gold, titles

K = 128
MODES = ("unary", "given", "link", "all")
HOME = CACHE / "pivot"
SAVE = OUT / "pivot"


class Book(Volume):
    def __init__(self, j):
        super().__init__(j)
        self.bank = Relation.from_text(self.x["docs"])
        ids, self.local, self.channels = read(j)
        np.testing.assert_array_equal(ids, self.ids)
        self.order = np.argsort(-self.prior, axis=1, kind="stable")
        self.rank = np.take_along_axis(self.ids, self.order, axis=1)
        self.logits = np.take_along_axis(self.prior, self.order, axis=1)
        with np.load(cache(j)) as v:
            self.link = np.unpackbits(v["links"], axis=2)
            self.weights = v["weights"]
            self.df = v["df"]
            self.topics = v["topic"]
        with np.load(BASE / f"bge-{j}.npz") as v:
            self.d = v["d"]
            self.q = v["q"]

    def sample(self, u, k=K):
        pos = self.order[u, :k]
        ids = self.rank[u, :k]
        return Request(
            ids,
            self.prior[u, pos],
            self.local[u, pos],
            self.words[ids],
            self.d[ids],
            self.q[u],
            self.channels[u, pos],
            self.topics[u, pos],
            self.link[u, pos],
            self.weights[u],
            self.df[u],
            self.x["questions"][u],
            self.bank,
        )


def training(j):
    if j not in titles("train"):
        raise ValueError("No validation or test labels")
    v = Book(j)
    loc, hit, _ = marks(gold(j), v.rank[:, :K])
    values = []
    y = []
    weight = []
    for i, yes in zip(loc, hit, strict=True):
        if not yes.any():
            continue
        pivots = np.flatnonzero(yes)
        features = v.sample(i).design(pivots)
        mask = pivots[:, None] != np.arange(K)
        labels = np.broadcast_to(yes, mask.shape)[mask]
        values.append([a[mask] for a in features])
        y.append(labels)
        weight.append(np.full(len(labels), 2 / len(pivots), "f"))
    return (
        [np.concatenate(g) for g in zip(*values, strict=True)],
        np.concatenate(y),
        np.concatenate(weight),
    )


def file(kind):
    return SAVE / (kind + ".cbm")


def prepare():
    HOME.mkdir(exist_ok=True)
    SAVE.mkdir(exist_ok=True)
    data = []
    for j in titles("train"):
        start = time.perf_counter()
        x, y, w = training(j)
        print(j, len(y), y.sum(), round(time.perf_counter() - start, 3), flush=True)
        data.append((x, y, w))
    a, b, c = zip(*data, strict=True)
    features = [np.concatenate(g) for g in zip(*a, strict=True)]
    y = np.concatenate(b).astype("i")
    weights = np.concatenate(c)
    del a, b, c, data
    rows = []
    for k in MODES:
        start = time.perf_counter()
        x = pack(features, k)
        cb = CatBoostClassifier(
            iterations=200,
            depth=6,
            learning_rate=0.085,
            border_count=96,
            l2_leaf_reg=6.0,
            random_seed=9818,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
        )
        cb.fit(x, y, sample_weight=weights)
        cb.save_model(str(file(k)))
        row = dict(
            name=k,
            samples=len(y),
            features=x.shape[1],
            positives=y.sum(),
            mass=weights.sum(),
            bytes=file(k).stat().st_size,
            seconds=time.perf_counter() - start,
        )
        print(row, flush=True)
        rows.append(row)
        del x
    write("pivot_fit", rows)


def path(j):
    return HOME / f"pivot-{j}.npz"


def predict(part, pilot=False):
    models = {k: CatBoostClassifier().load_model(str(file(k))) for k in MODES}
    gate = Gate.load(GATE)
    records = []
    for j in titles(part)[: 1 if pilot else None]:
        start = time.perf_counter()
        v = Book(j)
        n = v.n if not pilot else 3
        shape = posterior(
            ((quantity(v.x["questions"][:n]) - gate.offset) / gate.scale) @ gate.shape
        )
        estimates = {k: np.empty((n, K, K), "f") for k in MODES}
        charges = np.zeros(len(MODES) + 1)
        init = time.perf_counter()
        for u in range(n):
            t = time.perf_counter()
            base = v.sample(u).design(np.arange(K))
            end = time.perf_counter()
            charges[0] += end - t
            for i, k in enumerate(MODES):
                now = time.perf_counter()
                x = pack(base, k)
                pred = models[k].predict(
                    x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
                )
                estimates[k][u] = pred.reshape(K, K)
                charges[i + 1] += time.perf_counter() - now
        before = time.perf_counter()
        inputs = dict(ids=v.rank[:n], prior=v.logits[:n].astype("f"), shape=shape)
        if pilot:
            print({k: np.round([a.min(), a.max()], 3) for k, a in estimates.items()}, charges)
            return
        np.savez(path(j), **inputs, **estimates)
        elapsed = time.perf_counter() - before
        row = dict(
            book=j,
            n=v.n,
            setup=init - start,
            features=charges[0],
            **dict(zip(MODES, charges[1:], strict=True)),
            save=elapsed,
            bytes=path(j).stat().st_size,
        )
        records.append(row)
        print(j, n, round(sum(charges), 3), flush=True)
    write(f"pivot_cost_{part}", records)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "train":
            prepare()
        elif job == "pilot":
            predict("val", True)
        elif job in ("val", "test"):
            predict(job)
        else:
            raise ValueError(job)
