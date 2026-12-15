"""Regression test only. Replace review calls on a development title by known outputs.

This separate CPU check never writes a fresh request and never contributes times.
"""

from unittest.mock import patch

import mlx.core as mx
import numpy as np
from catboost import CatBoostClassifier

from src.conditional import fuse
from src.word_review import display

from . import words_live as live
from .bid_data import Review
from .bid_fit import Sensor
from .common import write
from .conditional_eval import masks
from .conditional_fit import Inference, ensemble
from .fragment_fit import model, prediction, rows
from .volume_data import BASE, full


def run():
    mx.set_default_device(mx.cpu)
    j = 16
    worker = live.Worker.__new__(live.Worker)
    worker.prior = Sensor("full")
    worker.teacher = ensemble()
    worker.compact = CatBoostClassifier().load_model(str(model("full_small")))
    worker.reviewer = "ettin400"
    worker.small = "ettin"
    source = full(j)
    q = source["questions"]
    corpus = dict(
        docs=source["docs"],
        offsets=source["offsets"],
        length=np.array([len(d.split()) for d in source["docs"]], "i"),
    )
    x = Review(j, worker.prior)
    design = rows(j, "full")
    project = Inference(worker.teacher, x, design)
    records = []
    stored = {f"{k}_{kind}_{limit}": use for k, kind, limit, _, use in masks(x)}
    for method in live.plans().values():
        small = method == live.SMALL
        with np.load(BASE / f"{'ettin' if small else 'ettin400'}-{j}.npz") as f:
            fee = f["tokens"]
            replies = f["scores"]
        if method in [live.STRONG, live.SMALL, live.BASIC]:
            kind, rule = method.split("/")
            answer = display(np.load(prediction(kind, j)).astype("d"), x.words, rule.split("_")[1])
            paid = np.full(x.fee.shape, method != live.BASIC, bool)
        else:
            reader, policy = method.split("/")
            paid = stored[policy]
            z = x.revise(paid, "feedback", "feedback")
            if reader == "blend":
                y = project.predict(paid, "observed", "16")
                z = fuse(y, z, paid, "all", 0.5)
            answer = display(z, x.words, "1" if reader == "blend" else "1.25")
        observed = np.zeros_like(paid)
        chosen = []
        for i in range(0, len(q), 32):
            ix = slice(i, i + 32)

            def prepare(net, docs, prompts, ids, selected, ix=ix, fee=fee):
                assert selected.all() and prompts == q[ix]
                np.testing.assert_array_equal(x.ids[ix, :32], ids)
                return fee[ix].copy(), None

            def oracle(net, seq, size, selected, batch, ix=ix, observed=observed, replies=replies):
                assert not (observed[ix] & selected).any()
                observed[ix] |= selected
                return np.where(selected, replies[ix], np.nan).astype("f"), size[selected].sum()

            with patch.object(live, "prepare", prepare), patch.object(live, "physical", oracle):
                got, _ = worker.serve((q[ix], x.ids[ix], design[ix]), corpus, method)
            chosen.append(got)
        got = np.vstack(chosen)
        charges = int(np.sum(observed != paid))
        changes = int(np.sum(np.any(got != answer, axis=1)))
        print(method, charges, changes, flush=True)
        records.append(
            dict(
                book=j,
                n=len(q),
                method=method,
                reads=observed.sum(),
                tokens=fee[observed].sum(),
                different=changes,
                charges=charges,
            )
        )
        if charges or changes:
            raise AssertionError("Implementation drift")
    write("words_parity", records)


if __name__ == "__main__":
    run()
