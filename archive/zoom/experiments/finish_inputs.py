"""Reprice the actual live shortlist and align the score cache by source ID."""

from time import perf_counter as clock

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE
from src.finish_counts import counts, inputs, match
from src.fragment_rank import marks
from src.race import nominees
from src.race_review import features, update

from .common import write
from .fragment_fit import model as tree
from .hop_data import titles
from .race_data import BASE, HOME, Volume, encode, gold, tokenizer

POST = "survival-2"
COUNTER = CACHE / "turns/finish-count.cbm"


def training(j):
    if j not in titles("train"):
        raise ValueError("Invalid training book")
    v = Volume(j)
    ix, y, t = marks(gold(j), v.ids)
    return inputs(v.x["questions"], v.prior)[ix], 5 * t + y.sum(1)


def fit():
    start = clock()
    x, y = [np.concatenate(t) for t in zip(*(training(j) for j in titles("train")), strict=True)]
    m = CatBoostClassifier(
        iterations=150,
        depth=5,
        learning_rate=0.07,
        random_seed=5632,
        border_count=64,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        l2_leaf_reg=6.0,
    ).fit(x, y)
    COUNTER.parent.mkdir(exist_ok=True, parents=True)
    m.save_model(str(COUNTER))
    log = dict(
        n=len(y),
        sources=(y // 5).sum(),
        present=(y % 5).sum(),
        labels=len(m.classes_),
        features=x.shape[1],
        bytes=COUNTER.stat().st_size,
        seconds=clock() - start,
    )
    write("finish_count_fit", [log])
    print(log, flush=True)


def read(model, questions, prior):
    z = inputs(questions, prior)
    return counts(model.classes_.astype("i"), model.predict_proba(z, thread_count=1))


def count_model():
    return CatBoostClassifier().load_model(str(COUNTER))


class Fresh:
    def __init__(self):
        import torch

        from .race_live import Calibration
        from .race_merge import restore

        torch.set_num_threads(1)
        self.cb = CatBoostClassifier().load_model(str(tree("full")))
        self.extra = Calibration()
        self.adjust = restore(POST, rule="tree")
        self.tokenizer = tokenizer()
        self.net = None

    def prices(self, v, paid):
        queries = v.x["questions"]
        corpus = v.x["docs"]
        rows, first, before = [], [], []
        for start in range(0, v.n, 32):
            with np.load(BASE / f"fragments/fresh/ask-{v.j}-{start}.npz") as f:
                z = f["x"].astype("f")
                ids = f["ids"]
                assert queries[start : start + len(z)] == f["questions"].tolist()
            raw = (
                self.cb.predict(
                    z.reshape(-1, z.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
                )
                .reshape(ids.shape)
                .astype("f")
                .astype("d")
            )
            rows.append(ids)
            first.append(raw)
            before.append(raw + self.extra.apply(z, raw, v.words[ids]))
        ids, raw, prior = map(np.vstack, (rows, first, before))
        sel = nominees(raw)
        ask = np.take_along_axis(ids, sel, axis=1)
        width = np.arange(sel.shape[1]) < paid[:, None]
        wanted, source, absent = match(v.selected, ask, width)
        reply = np.full(sel.shape, np.nan, "f")
        with np.load(HOME / f"{POST}-scores-{v.j}.npz") as old:
            assert np.array_equal(old["ids"], v.selected)
            reply[wanted] = old["values"][wanted[0], source]
        if len(absent[0]):
            from .race_model import model, predict

            if self.net is None:
                self.net = model("survival", 2)
            pairs = [(queries[i], corpus[ask[i, k]]) for i, k in zip(*absent, strict=True)]
            reply[absent] = predict(self.net, encode(self.tokenizer, pairs))
        assert np.array_equal(np.isfinite(reply), width)
        after = prior.copy()
        for w in np.unique(paid):
            if w > 0:
                row = paid == w
                a = sel[row, :w]
                x = features(raw[row], v.words[ids][row], a, reply[row, :w])
                after[row] = update(prior[row], a, self.adjust.change(x, "tree"))
        return ids, raw, after, len(absent[0])
