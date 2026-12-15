"""Reproduce the live service arithmetic for the book controller, without labels."""

import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import orjson
import torch
from catboost import CatBoostClassifier

from src.data import CACHE
from src.finish import NAMES, predict
from src.race import nominees
from src.race_review import features, update
from src.reading_budget import log_wait
from src.review_policy import Models, Panel
from src.review_spend import BLOCK, DEPTH, order
from src.review_tokens import Tape

from .common import write
from .finish_inputs import count_model, read
from .finish_read import FOLDER, GATE, POST, TEST, orders, path
from .fragment_fit import model as tree
from .race_data import HOME, Volume
from .race_device import model, physical
from .race_live import STORE, Calibration
from .race_merge import restore
from .race_panel import display
from .reread_live import load, stamp
from .turn_cache import saved


def live(j):
    return FOLDER / f"finish-live-{j}.npz"


class Reader:
    def __init__(self):
        self.counter = count_model()
        self.cb = CatBoostClassifier().load_model(str(tree("full")))
        self.extra = Calibration()
        self.adjust = restore(POST, rule="tree")
        self.gate = Models.load(HOME, (GATE,))
        self.net = model(POST)

    def serve(self, corpus, source, request):
        start = stamp()
        q, ids, z = request
        words = corpus["length"][ids]
        x = z.astype("f")
        raw = (
            self.cb.predict(
                x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
            )
            .reshape(ids.shape)
            .astype("f")
            .astype("d")
        )
        before = raw + self.extra.apply(x, raw, words)
        chosen = nominees(raw)
        ask = source.ask(self.net.t, q, np.take_along_axis(ids, chosen, axis=1))
        fee = ask.prices
        proposal = Panel(before, words, chosen, fee, np.array([len(t.split()) for t in q]))
        vx = self.gate.response(GATE, 0, *proposal.inputs(0))
        widths = DEPTH[order(vx, proposal.fee, int(fee.sum() // 4)).choice]
        paid = np.arange(96) < widths[:, None]
        replies, padded = physical(self.net, ask, paid)
        if not np.array_equal(np.isfinite(replies), paid):
            raise ArithmeticError("Uncharged response")
        after = before.copy()
        for w in np.unique(widths):
            if w > 0:
                row = widths == w
                a = chosen[row, :w]
                v = features(raw[row], words[row], a, replies[row, :w])
                after[row] = update(before[row], a, self.adjust.change(v, "tree"))
        mask = display(after - 0.5 * log_wait(words, 1024.0), words, "nested")
        t = stamp()
        law = read(self.counter, q, raw)
        mid = stamp()
        p = predict(after, law, mask)
        end = stamp()
        return dict(
            ids=ids,
            raw=raw,
            logits=after,
            mask=mask,
            widths=widths,
            counts=law,
            **{name: p.values(name) for name in NAMES},
            site=p.site,
        ), dict(
            n=len(q),
            reviews=paid.sum(),
            paid=fee[paid].sum(),
            padded=padded,
            reader=t - start,
            count=mid - t,
            field=end - mid,
            extra=end - t,
        )


def run(stage):
    if stage == "smoke":
        mx.set_default_device(mx.cpu)
    elif stage != "gpu":
        raise ValueError("Choose smoke or gpu")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    t = stamp()
    reader = Reader()
    setup = stamp() - t
    logs, audit = [], []
    for j in [16, *TEST]:
        opening = stamp()
        corpus = orjson.loads((STORE / f"passages-{j}.json").read_bytes())
        corpus["length"] = np.array(corpus["length"], "i")
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            temp = Path(folder) / "address.npz"
            Tape.write(reader.net.t, corpus["docs"], temp)
            tape = Tape.open(temp)
        startup = stamp() - opening
        source = Volume(j)
        assert corpus["docs"] == source.x["docs"]
        all_ = []
        for start in range(0, source.n, BLOCK):
            f = stamp()
            request = load(STORE, j, start)
            disk = stamp() - f
            if stage == "smoke":
                data, note = reader.serve(corpus, tape, tuple(a[:3] for a in request))
                assert note["n"] == 3 and np.isfinite(data["last"]).all()
                print(note, flush=True)
                return
            assert request[0] == source.x["questions"][start : start + BLOCK]
            data, note = reader.serve(corpus, tape, request)
            all_.append(data)
            logs.append(dict(book=j, start=start, disk=disk, **note))
        whole = {k: np.concatenate([a[k] for a in all_]) for k in all_[0]}
        ids, sets = saved(j)
        assert np.array_equal(ids, whole["ids"])
        width = orders(j, source)
        if not np.array_equal(width, whole["widths"]):
            raise ArithmeticError("Live spending changed")
        delivered = sets["cap4", "nested"]
        drift = (delivered != whole["mask"]).any((1, 2))
        with np.load(path(j)) as v:
            assert np.array_equal(whole["ids"], v["ids"])
            assert np.allclose(whole["raw"], v["raw"], atol=1e-6, rtol=0.0)
            assert np.array_equal(v["mask"], delivered)
            diff = abs(whole["last"] - v["last"])
            delta = abs(whole["logits"] - v["logits"])
        entry = dict(
            book=j,
            n=len(ids),
            startup=startup,
            setup=setup,
            different=drift.sum(),
            mean=diff.mean(),
            maximum=diff.max(),
            logit=delta.max(),
        )
        print(entry, flush=True)
        if drift.any():
            # The served paragraphs are always the source of truth for the new prompts.
            p = predict(whole["logits"], whole["counts"], delivered)
            whole.update({name: p.values(name) for name in NAMES}, site=p.site, mask=delivered)
        np.savez_compressed(live(j), **whole, changed=drift)
        audit.append(entry)
    write("finish_live_blocks", logs)
    write("finish_live_audit", audit)


if __name__ == "__main__":
    run(*sys.argv[1:])
