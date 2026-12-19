"""Small bounded pair interactions. The target is used only for loss and evaluation."""

import csv
import html
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.bridges import features
from src.data import CACHE, OUT, RESULTS, key
from src.net import tokenizer

from .common import write
from .hot_data import examples
from .hot_pair import predict


def prep(item, model):
    node, pair, links, ij = features(item["q"], item["titles"], item["docs"])
    logit = predict(model, np.column_stack([pair, links]))
    rank = np.argsort(-logit, kind="stable")[:4]
    pairs = ij[rank]
    return logit[rank], pairs


def parts(q, titles, docs, select):
    # Sort inside pairs by hashed title, as in the main experiment. Truncate each page independently.
    pages = {j: html.unescape(titles[j]) + ". " + html.unescape(docs[j]) for j in np.unique(select)}
    return q, pages


def enc(q, titles, docs, idx, tok, limit=128, qlimit=64):
    question, pages = parts(q, titles, docs, idx)
    texts = [question, *pages.values()]
    codes = tok.encode_batch(texts, add_special_tokens=False)
    prompt = codes[0].ids[:qlimit]
    page = {t: c.ids[:limit] for t, c in zip(pages, codes[1:], strict=True)}
    return [[50281, *prompt, 50282, *page[i], 50282, *page[j], 50282] for i, j in idx]


def build(split):
    if (CACHE / f"joint-pair-{split}.npz").exists():
        return
    protected = set()
    if split in ("residual", "hold"):
        for panel in ["fit", "tune", "test"] + (["residual"] if split == "hold" else []):
            path = RESULTS / f"hot_{panel}_ids.csv"
            with path.open() as f:
                protected.update(r["qhash"] for r in csv.DictReader(f))
    model = CatBoostClassifier().load_model(str(OUT / "hot-links.cbm"))
    tok = tokenizer("ettin")
    assert (tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")) == (50281, 50282)
    texts = []
    scores = []
    selected = []
    nq = []
    truth = []
    records = []
    skips = 0
    start = time.perf_counter()
    for i, x in enumerate(examples(split)):
        h = key(x["q"])
        if h in protected:
            skips += 1
            continue
        z, idx = prep(x, model)
        a = enc(x["q"], x["titles"], x["docs"], idx, tok)
        texts.extend(a)
        hits = np.array(x["gold"], "i1")[idx].sum(1)
        # Pad small pools only for rectangular scoring. Mask all artificial candidates.
        sizes = len(z)
        nq.append(sizes)
        if sizes < 4:
            texts.extend([a[0]] * (4 - sizes))
            z = np.pad(z, (0, 4 - sizes), constant_values=-1.0e6)
            idx = np.pad(idx, ((0, 4 - sizes), (0, 0)))
            hits = np.pad(hits, (0, 4 - sizes))
        scores.append(z)
        selected.append(idx)
        truth.append(hits)
        records.append(
            dict(
                id=x["id"],
                category=x["category"],
                qhash=h,
                n=len(x["titles"]),
                pairs=len(x["titles"]) * (len(x["titles"]) - 1) // 2,
            )
        )
        if (i + 1) % 1024 == 0:
            print(split, i + 1, round(time.perf_counter() - start, 1), flush=True)
    offsets = np.cumsum([0] + [len(x) for x in texts], dtype="i8")
    ids = np.fromiter((c for a in texts for c in a), dtype="u2", count=int(offsets[-1]))
    np.savez(
        CACHE / f"joint-pair-{split}.npz",
        offsets=offsets,
        ids=ids,
        prior=scores,
        pairs=np.asarray(selected, dtype="i1"),
        lengths=nq,
        hits=np.asarray(truth, dtype="i1"),
    )
    if split in ("residual", "hold"):
        write("hot_" + split + "_ids", records)
    else:
        with (RESULTS / f"hot_{split}_ids.csv").open() as f:
            assert [x["id"] for x in records] == [r["id"] for r in csv.DictReader(f)]
        orig = np.load(RESULTS / f"hot_{split}_predictions.npz")
        assert np.array_equal(orig["links"], np.asarray(selected)[:, 0])
    print(
        split,
        len(scores),
        "excluded",
        skips,
        "ids",
        ids.size,
        "took",
        round(time.perf_counter() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        build(s)
