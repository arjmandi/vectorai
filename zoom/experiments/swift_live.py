"""Fresh, known-title retrieval. Rebuild the static book, resolve and return actual paragraphs."""

import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import orjson
import pandas as pd
import torch
from scipy import sparse

from src.coincidence import positional
from src.coincident_reader import PositionBook
from src.coincident_text import Words, expanded, read_sparse
from src.data import CACHE, RESULTS
from src.library_search import MiniBook, order, take
from src.native import extension
from src.review_tokens import Tape
from src.source_query import heat_dict

from .common import write
from .price_live import write_book
from .race_device import model, physical
from .race_live import LOCK, PLAN, POLICY
from .race_live import Worker as Earlier
from .race_merge import TRIALS, restore
from .race_panel import display
from .reread_live import stamp
from .swift_eval import grade, summarize
from .swift_fit import State, chosen
from .swift_score import SPEC, Index
from .volume_data import full, titles
from .words_front import Builder

WIDTHS = (0, 8, 24, 48, 64, 96)
BLOCK = 32


def prepare(root, j, writer, tokenizer):
    start = stamp()
    x = full(j)
    b = MiniBook.build(x["docs"], {})
    b.bank["sse"] = writer.tables["sse"].encode(x["docs"])
    b.save(root / "terms.npz")
    np.save(root / "filters.npy", heat_dict(b.bank["sse"]))
    sparse.save_npz(
        root / "expand.npz", expanded(writer.tables["shimmer"], x["docs"]), compressed=False
    )
    (root / "docs.json").write_bytes(orjson.dumps(dict(docs=x["docs"], offsets=x["offsets"])))
    stored = stamp()
    source = orjson.loads((root / "docs.json").read_bytes())
    host = PositionBook(
        MiniBook.load(root / "terms.npz", "static"),
        table=read_sparse(root / "expand.npz"),
        filters=np.load(root / "filters.npy"),
    )
    opened = stamp()
    base = sum(f.stat().st_size for f in root.iterdir())
    Words.compile(b, x["docs"]).save(root / "pairs.npz")
    host.positional = positional(Words.load(root / "pairs.npz"))
    extra = stamp()
    Tape.write(tokenizer, source["docs"], root / "tape.npz")
    tape = Tape.open(root / "tape.npz")
    finish = stamp()
    return (
        source,
        host,
        tape,
        x["questions"],
        dict(
            book=j,
            build=stored - start,
            load=opened - stored,
            positions=extra - opened,
            cache=finish - extra,
            base=base,
            word_bytes=(root / "pairs.npz").stat().st_size,
            cache_bytes=(root / "tape.npz").stat().st_size,
        ),
    )


class Worker:
    def __init__(self):
        start = stamp()
        manifest, forms = chosen()
        self.plan = {name: cfg for name, cfg in forms.items() if cfg.width in WIDTHS}
        assert {manifest[k] for k in ("either_best", "either_efficient", "direct_best")} <= set(
            self.plan
        )
        self.writer = {key: Index([key]) for key in ("direct", "pairs")}
        self.adjust = {key: restore("swift-" + key, rule="blend") for key in self.writer}
        ready = stamp()
        self.net = model(SPEC)
        loaded = stamp()
        assert np.isfinite(self.net.batch([("Which subject?", "The theatre.")], limit=384)).all()
        for mod in ("admission", "quick_book"):
            extension(mod)
        self.loads = [dict(writer=ready - start, weights=loaded - ready, warmup=stamp() - loaded)]

    def read(self, x, host, tape, q, cfg):
        start = stamp()
        d = cfg.width
        ids, p = self.writer[cfg.writer].query(host, q)
        costs = host.book.words[ids]
        prior = p[cfg.writer]
        if d:
            sel = order(prior, d)
            batch = tape.ask(self.net.t, q, take(ids, sel))
            ready = stamp()
            values, padded = physical(self.net, batch, np.ones_like(sel, bool))
            done = stamp()
            charge = int(batch.prices.sum())
        else:
            sel = np.empty((len(q), 0), "i")
            values = np.empty((len(q), 0), "f")
            ready = done = stamp()
            charge = padded = 0
        y = cfg.value(self.adjust[cfg.writer], prior, costs, sel, values)
        outputs = {m: display(y, costs, m) for m in TRIALS}
        length = 0
        for shows in outputs.values():
            for case, row in zip(shows, ids, strict=True):
                levels = [np.sort(row[take_]) for take_ in case]
                length += len(
                    orjson.dumps(
                        [[(int(i), x["offsets"][i], x["docs"][i]) for i in view] for view in levels]
                    )
                )
        end = stamp()
        return (
            ids,
            outputs,
            dict(
                n=len(q),
                reads=d * len(q),
                tokens=charge,
                padded=padded,
                initial=ready - start,
                verify=done - ready,
                emit=end - done,
                seconds=end - start,
                response=length,
            ),
        )


class Context:
    def __init__(self, smoke):
        begin = stamp()
        extension("demand")
        self.builder = Builder()
        end = stamp()
        self.reader = Earlier(
            json.loads(PLAN.read_bytes())["selected"], json.loads(POLICY.read_bytes())
        )
        self.options = {
            k: self.reader.options[k]
            for k in ("free", "small", "fixed24", "fixed96", "cap4", "large")
            if not (smoke and k == "large")
        }
        loaded = stamp()
        for net in [self.reader.net, self.reader.small] + ([] if smoke else [self.reader.large]):
            assert np.isfinite(net.batch([("Which subject?", "The theatre.")], limit=384)).all()
        self.loads = dict(
            context_writer=end - begin,
            context_weights=loaded - end,
            context_warmup=stamp() - loaded,
        )

    @torch.inference_mode()
    def prepare(self, j):
        start = stamp()
        x = full(j)
        parts, ledger = write_book(self.builder, j, x["docs"], x["offsets"])
        parts["fragments"], row = self.builder.write_short(x["docs"], j)
        ledger.append(row)
        data = dict(docs=parts["text"].docs, offsets=x["offsets"], length=parts["text"].sizes)
        assert data["docs"] == x["docs"]
        return (
            parts,
            data,
            dict(context=stamp() - start, context_bytes=sum(k["bytes"] for k in ledger)),
        )

    @torch.inference_mode()
    def query(self, parts, q):
        start = stamp()
        ids, features, _ = self.builder.serve(parts, q)
        return (q, ids, features), stamp() - start

    def serve(self, request, corpus, tape, role, charge):
        start = stamp()
        y, _, width, bill = self.reader.serve(request, corpus, tape, self.options[role])
        elapsed = stamp() - start
        assert np.sum(width) == bill["reads"]
        sums = {k: bill[k] for k in ("n", "reads", "tokens", "padded", "verify", "response")}
        return (
            request[1],
            y,
            dict(**sums, initial=charge, emit=elapsed - bill["verify"], seconds=charge + elapsed),
        )


def compare(shows, ref, ids, orig):
    changed = (shows != ref).any((1, 2))
    names = (ids != orig).any(1)
    for i in np.flatnonzero(names):
        changed[i] = any(
            not np.array_equal(np.sort(orig[i, a]), np.sort(ids[i, b]))
            for a, b in zip(ref[i], shows[i], strict=True)
        )
    return dict(proposals=int(names.sum()), answers=int(changed.sum()))


def measure(worker, baseline, j, smoke):
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        source, host, tape, qs, index = prepare(
            Path(folder), j, worker.writer["direct"], worker.net.t
        )
    parts, corpus, invoice = baseline.prepare(j)
    index.update(invoice)
    assert source["docs"] == corpus["docs"] and np.array_equal(host.book.words, corpus["length"])
    rng = np.random.default_rng(515381 + j)
    charges = []
    samples = {name: [] for name in (*worker.plan, *baseline.options)}
    if smoke:
        qs = qs[:1]
    for begin in range(0, len(qs), BLOCK):
        q = qs[begin : begin + BLOCK]
        request, clock = baseline.query(parts, q)
        for slot, name in enumerate(rng.permutation(list(samples)).tolist()):
            if name in worker.plan:
                ids, results, bill = worker.read(source, host, tape, q, worker.plan[name])
            else:
                ids, results, bill = baseline.serve(request, corpus, tape, name, clock)
            samples[name].append((ids, results))
            charges.append(dict(book=j, start=begin, slot=slot, method=name, **bill))
            print(j, begin, name, bill["reads"], round(bill["seconds"], 3), flush=True)
    if smoke:
        return [], charges, index, []
    scores = []
    audits = []
    charges_ = pd.DataFrame(charges)
    for name in samples:
        local = name in worker.plan
        cfg = worker.plan.get(name)
        v = State(j, cfg.writer if local else "direct")
        assert v.n == len(qs) and v.x["docs"] == source["docs"] and v.x["questions"] == qs
        assert np.array_equal(host.book.words, v.words)
        seen = np.vstack([a for a, _ in samples[name]])
        assert seen.shape == v.ids.shape and (np.diff(np.sort(seen, axis=1), axis=1) > 0).all()
        c = charges_[charges_.method == name]
        paid = (
            c[["reads", "tokens", "padded", "initial", "verify", "emit", "seconds", "response"]]
            .sum()
            .to_dict()
        )
        assert paid["padded"] >= paid["tokens"]
        if local:
            plan = cfg.value(
                worker.adjust[cfg.writer],
                v.prior,
                v.cost,
                v.sel[:, : cfg.width],
                v.z[:, : cfg.width],
            )
            trial = {m: display(plan, v.cost, m) for m in TRIALS}
            orig = v.ids
            assert paid["reads"] == v.n * cfg.width
            pair = cfg.writer == "pairs"
            amount = (
                index["build"]
                + index["load"]
                + pair * index["positions"]
                + (cfg.width > 0) * index["cache"]
            )
            size = (
                index["base"] + pair * index["word_bytes"] + (cfg.width > 0) * index["cache_bytes"]
            )
        else:
            amount = index["context"] + (name != "free") * index["cache"]
            size = index["context_bytes"] + (name != "free") * index["cache_bytes"]
            with np.load(LOCK / f"served-{j}.npz") as r:
                orig = r["ids"]
                trial = {
                    m: np.unpackbits(r[baseline.options[name] + "|" + m], axis=2, count=512).astype(
                        bool
                    )
                    for m in TRIALS
                }
        v.ids = seen
        v.cost = v.words[v.ids]
        v.labels()
        bill = dict(
            **paid, build=amount, bytes=size, warm=paid["seconds"], total=amount + paid["seconds"]
        )
        for m in TRIALS:
            show = np.concatenate([h[m] for _, h in samples[name]])
            scores.extend(grade(v, m, show, name, bill))
            audits.append(
                dict(book=j, method=name, mode=m, n=v.n, **compare(show, trial[m], seen, orig))
            )
    return scores, charges, index, audits


def reconcile(phase):
    tag = "swift_live_" + phase
    table, blocks, setup = [
        pd.read_csv(RESULTS / (tag + "_" + k + ".csv")) for k in ("books", "blocks", "index")
    ]
    assert not blocks.duplicated(["book", "start", "method"]).any()
    assert not blocks.duplicated(["book", "start", "slot"]).any()
    assert not setup.book.duplicated().any()
    np.testing.assert_allclose(blocks.seconds, blocks.initial + blocks.verify + blocks.emit)
    assert (blocks.tokens <= blocks.padded).all() and (blocks.response > 0).all()
    assert (blocks.groupby("method").n.sum() == (1953 if phase == "test" else 65)).all()
    a = blocks.groupby(["method", "book"])[
        ["n", "reads", "tokens", "padded", "seconds", "response"]
    ].sum()
    ref = (
        table[(table["mode"] == "single") & (table.subset == "primary")]
        .set_index(["method", "book"])
        .sort_index()
    )
    np.testing.assert_allclose(ref[a.columns], a)
    np.testing.assert_allclose(table.total, table.warm + table.build)
    summarize(tag, table.to_dict("records"), True, phase, matched=True)


def run(phase):
    if phase == "smoke":
        mx.set_default_device(mx.cpu)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    worker = Worker()
    baseline = Context(phase == "smoke")
    worker.loads[0].update(baseline.loads)
    tag = "swift_live_" + phase
    scores, blocks, build, audit = [], [], [], []
    if phase != "smoke":
        write(tag + "_setup", worker.loads)
    for j in [16] if phase != "test" else titles("test"):
        a, b, c, d = measure(worker, baseline, j, phase == "smoke")
        if phase == "smoke":
            return
        scores += a
        blocks += b
        build.append(c)
        audit += d
        for key, data in [
            ("books", scores),
            ("blocks", blocks),
            ("index", build),
            ("audit", audit),
        ]:
            write(tag + "_" + key, data)
    reconcile(phase)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("pilot", "test", "smoke"):
        raise ValueError("use pilot, test or smoke")
    run(sys.argv[1])
