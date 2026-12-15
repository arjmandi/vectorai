"""A new 512-address front end with two granularities of input, no stored queries or reviews."""

import gc
import sys
import tempfile
from time import perf_counter as clock

import numpy as np
import orjson
import torch
from catboost import CatBoostClassifier

from src.data import CACHE
from src.fragment_response import order_effect, planes
from src.fragments import decode, quantize, windows
from src.landmarks import Dictionary, parameters
from src.native import extension
from src.novel_hops import mixture
from src.path_inputs import descriptors
from src.shelf import signed
from src.surprise import Chosen

from .address_data import MODEL, Estimate
from .common import write
from .hop_data import titles
from .hop_encode import array
from .literary_bert import PREFIX
from .path_design import location
from .price_live import write_book
from .reread_front import Corpus
from .reread_plan import BLOCK
from .volume_data import BASE, full

STORE = BASE / "fragments" / "fresh"


class Builder(Corpus):
    def __init__(self):
        super().__init__()
        start = clock()
        self.chapter = Estimate()
        self.times.append(
            dict(
                model="terms",
                seconds=clock() - start,
                bytes=MODEL.stat().st_size + MODEL.with_suffix(".npy").stat().st_size,
            )
        )
        file = BASE / "topic-mixed--1.cbm"
        start = clock()
        self.topics = CatBoostClassifier().load_model(str(file))
        self.times.append(dict(model="topics", seconds=clock() - start, bytes=file.stat().st_size))

    def prepare(self, name, docs, offsets):
        v = super().prepare(name, docs, offsets)
        if name != "sparse":
            return v
        lex, topics = v
        d = Dictionary.build(docs)
        if d.index != lex.index:
            raise ValueError("Check chapter vocabulary")
        model = Chosen(d, self.chapter(d))
        a = model.weight("lift")
        variance = np.bincount(d.doc, a * a * model.q * (1.0 - model.q), minlength=len(docs))
        return lex, topics, d.records(a).T.tocsr(), np.maximum(variance, 1.0e-12) ** 0.5

    def write_short(self, docs, j):
        start = clock()
        ptr, ends, short = windows(docs)
        encoded = []
        for i in range(0, len(short), 4096):
            vec, lens = self.dense.embed(short[i : i + 4096], 128, 64)
            if np.any(np.asarray(lens) > 128):
                raise ValueError("Unexpected length")
            encoded.append(vec)
        code, scale, radius = quantize(np.vstack(encoded))
        ready = clock()
        with tempfile.TemporaryFile(dir=CACHE) as f:
            # Read back only arrays produced above.
            np.savez(f, ptr=ptr, ends=ends, code=code, scale=scale, radius=radius)
            f.flush()
            size = f.tell()
            del code, scale, radius, ptr, ends, encoded
            f.seek(0)
            restore = clock()
            with np.load(f) as z:
                ptr = z["ptr"]
                bank = decode(z["code"], z["scale"])
            end = clock()
        return (ptr, bank), dict(
            book=j,
            part="fragments",
            prepare=ready - start,
            save=restore - ready,
            load=end - restore,
            seconds=end - start,
            bytes=size,
        )

    def serve(self, parts, questions):
        pieces = {}
        text = parts["text"]
        store = parts["late"]
        lex, topics, chapter, norm = parts["sparse"]
        ptr, bank = parts["fragments"]
        t = clock()
        signals = lex.signals(questions)
        signals["bm"] = text.bm.score(questions).astype("f")
        signals["chapter"] = (
            (parameters(lex, Dictionary.queries(lex, questions), "log") @ chapter).toarray() / norm
        ).astype("f")
        t1 = clock()
        q = self.dense.embed([PREFIX + s for s in questions], 256, 32)[0]
        signals["dense"] = q @ parts["dense"].T
        signals["raw"] = self.dense.embed(questions, 256, 32)[0] @ parts["dense"].T
        t2 = clock()
        encoded = self.multi.encode_query(questions, batch_size=32, show_progress_bar=False)
        docs = np.arange(len(text.docs))
        response = np.stack([store.read(signed(array(z)), docs) for z in encoded])
        signals["late"] = response.sum(-1)
        signals["mixed"] = mixture(signals)
        t3 = clock()
        ids, local, ordered = descriptors(
            text.docs, questions, signals, response, np.diff(store.ptr), 512
        )
        pieces["local"] = local
        t4 = clock()
        topic = []
        order = []
        for i, s in enumerate(questions):
            terms, x = topics.inputs(
                s, ids[i, :32], [signals[k][i] for k in ("mixed", "late", "dense", "tfidf")]
            )
            scores = (
                self.topics.predict(x, prediction_type="RawFormulaVal", thread_count=1)
                if len(terms)
                else []
            )
            topic.append(topics.assign(terms, scores, x)[0][ids[i]])
            order.append(order_effect(ordered[i], signals["mixed"][i, ids[i]]))
        pieces["topic"] = np.asarray(topic, "f2")
        pieces["order"] = np.asarray(order, "f2")
        t5 = clock()
        loc, _, short = windows(questions, True)
        query = self.dense.embed([PREFIX + s for s in short], 128, 32)[0]
        t6 = clock()
        features = []
        for i in range(len(questions)):
            vec = np.vstack((q[i], query[loc[i] : loc[i + 1]]))
            broad = vec @ parts["dense"].T
            feat, _ = planes(broad[0], broad[1:], vec @ bank.T, ptr, ids[i])
            features.append(feat)
        for k in ("query", "doc", "both", "field"):
            pieces[k] = np.asarray([r[k] for r in features], "f2")
        attr = np.concatenate(list(pieces.values()), axis=-1)
        if attr.shape != (len(questions), 512, 287) or not np.isfinite(attr).all():
            raise ValueError("Bad fresh features")
        t7 = clock()
        intervals = np.diff([t, t1, t2, t3, t4, t5, t6, t7])
        bill = dict(
            zip(
                ("sparse", "dense", "late", "local", "relations", "questions", "fine"),
                intervals,
                strict=True,
            )
        )
        return ids, attr, bill


def book(server, j, source):
    STORE.mkdir(exist_ok=True, parents=True)
    t0 = clock()
    docs, offsets = source["docs"], source["offsets"]
    parts, costs = write_book(server, j, docs, offsets)
    parts["fragments"], row = server.write_short(docs, j)
    costs.append(row)
    text = STORE / f"passages-{j}.json"
    text.write_bytes(
        orjson.dumps(dict(docs=docs, offsets=offsets, length=parts["text"].sizes.tolist()))
    )
    t1 = clock()
    prompts = source["questions"]
    ids = []
    log = []
    for start in range(0, len(prompts), BLOCK):
        q = prompts[start : start + BLOCK]
        now = clock()
        a, z, bill = server.serve(parts, q)
        ix = clock()
        out = STORE / f"ask-{j}-{start}.npz"
        np.savez(out, questions=np.array(q), ids=a, x=z)
        end = clock()
        log.append(
            dict(
                book=j,
                start=start,
                n=len(a),
                retrieve=ix - now,
                export=end - ix,
                total=end - now,
                bytes=out.stat().st_size,
                **bill,
            )
        )
        ids.append(a)
    t2 = clock()
    # Read old addresses only for drift measurement after serving all requests.
    with np.load(location(j)) as v:
        ref = v["ids"]
    ids = np.vstack(ids)
    over = {}
    for k in (32, 512):
        over[f"overlap{k}"] = np.mean(
            [np.isin(a[:k], b[:k]).mean() for a, b in zip(ids, ref, strict=True)]
        )
        over[f"same{k}"] = (ids[:, :k] == ref[:, :k]).all(1).mean()
    return (
        dict(
            book=j,
            n=len(ids),
            passages=len(docs),
            words=sum(len(s.split()) for s in docs),
            build=t1 - t0,
            request=t2 - t1,
            total=t2 - t0,
            index_bytes=sum(o["bytes"] for o in costs),
            extra_text=text.stat().st_size,
            payload=sum(a["bytes"] for a in log),
            **over,
        ),
        costs,
        log,
    )


@torch.inference_mode()
def run(part):
    if part not in ["pilot", "test"]:
        raise ValueError("Use the designated rehearsal or held-out set")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    extension("demand")
    tag = f"words_front_{part}"
    server = Builder()
    write(tag + "_setup", server.times)
    rows = []
    payments = []
    asks = []
    for j in [16] if part == "pilot" else titles(part):
        info, fees, blocks = book(server, j, full(j))
        rows.append(info)
        payments += fees
        asks += blocks
        print(
            j,
            info["n"],
            round(info["total"], 3),
            round(info["overlap32"], 5),
            round(info["overlap512"], 5),
            flush=True,
        )
        write(tag, rows)
        write(tag + "_parts", payments)
        write(tag + "_blocks", asks)
        gc.collect()


if __name__ == "__main__":
    run(sys.argv[1])
