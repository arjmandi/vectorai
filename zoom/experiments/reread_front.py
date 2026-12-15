"""Materialize independent, freshly scored requests for a second, MLX process.

Use the CPU environment of price_live. Store prepared shortlists for this
timing run only. None of the per-question feature arrays ship in the release.
"""

import gc
import sys
from time import perf_counter as clock

import numpy as np
import orjson
import torch
from catboost import CatBoostClassifier

from src.connections import Dictionary
from src.native import extension
from src.novel_hops import mixture
from src.shelf import signed

from .bridge_topics import root
from .common import write
from .hop_data import chapter, titles
from .hop_encode import array
from .literary_bert import PREFIX
from .price_live import System, write_book
from .reread_plan import BLOCK
from .topic_rank import descriptors
from .volume_data import full


class Corpus(System):
    def prepare(self, name, docs, offsets):
        v = super().prepare(name, docs, offsets)
        if name == "sparse":
            # The prior descriptor also needs a binary query against the
            # same postings used for term frequencies.
            v.operators["binary"] = v.operators["stem"]
            return v, Dictionary.build(docs)
        return v


def retrieve(server, parts, model, queries, task):
    text = parts["text"]
    shelf = parts["late"]
    sparse, topics = parts["sparse"]
    n = len(text.docs)
    s = sparse.signals(queries)
    s["bm"] = text.bm.score(queries).astype("f")
    s["dense"] = server.dense.embed([PREFIX + q for q in queries], 256, 32)[0] @ parts["dense"].T
    s["raw"] = server.dense.embed(queries, 256, 32)[0] @ parts["dense"].T
    encoded = server.multi.encode_query(queries, batch_size=32, show_progress_bar=False)
    response = np.stack([shelf.read(signed(array(z)), np.arange(n)) for z in encoded])
    if response.shape != (len(queries), n, 32):
        raise ValueError(f"Unexpected late responses {response.shape}")
    s["late"] = response.sum(-1)
    s["mixed"] = mixture(s)
    proposal = np.argsort(-s["mixed"], axis=1, kind="stable")[:, :32]
    book = dict(docs=text.docs, questions=queries)
    local = descriptors(book, s, proposal, "mixed", response)
    meetings = []
    for i, query in enumerate(queries):
        terms, x = topics.inputs(
            query, proposal[i], [s[k][i] for k in ("mixed", "late", "dense", "tfidf")]
        )
        r = model.predict(x, prediction_type="RawFormulaVal", thread_count=2) if len(terms) else []
        extra = topics.assign(terms, r, x)[0][proposal[i]]
        if task == "volume":
            extra = extra.astype("f2")
        meetings.append(extra)
    features = np.concatenate([local, np.asarray(meetings, dtype="f")], axis=-1).astype("f")
    if features.shape != (len(queries), 32, 161) or not np.isfinite(features).all():
        raise ValueError(f"Invalid purchase attributes {features.shape}")
    return proposal, features


def index(task, j, server, model):
    path = root(task) / "service"
    path.mkdir(exist_ok=True)
    corpus = chapter(j) if task == "hop" else full(j)
    t0 = clock()
    docs = corpus["docs"]
    offsets = (
        corpus["offsets"] if task == "volume" else [(j, i, 0, len(v)) for i, v in enumerate(docs)]
    )
    parts, fees = write_book(server, j, docs, offsets)
    # Transfer text and index coordinates via the common read-only artifact.
    text = path / f"passages-{j}.json"
    text.write_bytes(orjson.dumps(dict(docs=docs, offsets=offsets)))
    t1 = clock()
    queries = corpus["questions"]
    ids, blocks = [], []
    for start in range(0, len(queries), BLOCK):
        q = queries[start : start + BLOCK]
        t = clock()
        ix, x = retrieve(server, parts, model, q, task)
        score = clock()
        file = path / f"ask-{j}-{start}.npz"
        np.savez(file, questions=np.array(q), ids=ix, x=x)
        end = clock()
        ids.append(ix)
        blocks.append(
            dict(
                book=j,
                start=start,
                n=len(ix),
                retrieve=score - t,
                export=end - score,
                total=end - t,
                bytes=file.stat().st_size,
            )
        )
    t2 = clock()
    # Read old addresses for a post-service drift diagnostic only.
    with np.load(root(task) / f"rerank-{j}.npz") as f:
        ref = f["ids"]
    ids = np.vstack(ids)
    overlap = (ids[:, :, None] == ref[:, None, :]).any(2)
    same = (ids == ref).all(1)
    out = dict(
        book=j,
        n=len(queries),
        passages=len(docs),
        words=sum(len(v.split()) for v in docs),
        build=t1 - t0,
        request=t2 - t1,
        total=t2 - t0,
        index_bytes=sum(v["bytes"] for v in fees),
        extra_text=text.stat().st_size,
        payload=sum(a["bytes"] for a in blocks),
        same=same.mean(),
        overlap=overlap.mean(),
    )
    return out, fees, blocks


@torch.inference_mode()
def run(task, part):
    assert task in ("hop", "volume") and part in ("test", "pilot")
    tag = f"{task}_reread_front_{part}"
    extension("demand")
    server = Corpus()
    model_file = root(task) / "topic-mixed--1.cbm"
    t = clock()
    model = CatBoostClassifier().load_model(str(model_file))
    extra = dict(model="topics", seconds=clock() - t, bytes=model_file.stat().st_size)
    write(tag + "_setup", server.times + [extra])
    stats, costs, logs = [], [], []
    for j in [16] if part == "pilot" else titles(part):
        info, build, blocks = index(task, j, server, model)
        print(j, info["n"], round(info["total"], 3), round(info["overlap"], 4), flush=True)
        stats.append(info)
        costs += build
        logs += blocks
        write(tag, stats)
        write(tag + "_parts", costs)
        write(tag + "_blocks", logs)
        gc.collect()


if __name__ == "__main__":
    run(*sys.argv[1:])
