"""Freeze the validation source independently from the answer annotations."""

import hashlib
import sys
from collections import Counter

import numpy as np

from src.caraway import encode, normalized
from src.caraway_reader import WordReader
from src.cumin import contexts, fold, integrate, select, training_keys
from src.cumin_train import arrays
from src.ginger import FILE, GOLD, HASH, HOME, SIZE, SOURCE, URL, N, Source, public
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .fetch import download, sha


def export():
    import pyarrow.parquet as pq

    download(URL, FILE)
    check(FILE.stat().st_size == SIZE and sha(FILE) == HASH)
    a = SOURCE.with_suffix(".pending")
    b = GOLD.with_suffix(".pending")
    src, gold = hashlib.sha256(), hashlib.sha256()
    cnt = Counter()
    titles, questions = [], []
    with a.open("wb") as s, b.open("wb") as t:
        number = 0
        for batch in pq.ParquetFile(FILE).iter_batches(batch_size=64, use_threads=False):
            for r in batch.to_pylist():
                number += 1
                if r["language"] != "english":
                    continue
                c = r["passage_answer_candidates"]
                raw = dict(
                    id=number,
                    title=r["document_title"],
                    question=r["question_text"],
                    plaintext=r["document_plaintext"],
                    ranges=list(
                        zip(c["plaintext_start_byte"], c["plaintext_end_byte"], strict=True)
                    ),
                )
                src.update(encode(s, raw))
                gold.update(encode(t, dict(id=number, annotations=r["annotations"])))
                v = Source.make(raw, True)
                cnt.update(v.counts())
                titles.append(v.title)
                questions.append(v.question)
    check(cnt["n"] == N and cnt["words"] == 4776756 and cnt["candidates"] == 53555)
    for scratch, final in ((a, SOURCE), (b, GOLD)):
        if final.exists():
            check(sha(scratch) == sha(final))
            scratch.unlink()
        else:
            scratch.replace(final)
    return (
        dict(
            **cnt,
            all_languages=number,
            titles=len(set(titles)),
            questions=len(set(questions)),
            sha=HASH,
            source=src.hexdigest(),
            labels=gold.hexdigest(),
        ),
        titles,
        questions,
    )


def matches(titles, questions):
    target_t, target_q = set(titles), set(questions)
    orig_t, orig_q = map(set, zip(*training_keys(), strict=True))
    _, chosen = select()
    data = arrays()
    idx = np.flatnonzero(data["desc"][:, 5] == 0)
    z = WordReader()
    ad_t = set()
    ad_q = set()
    used = 0
    for j, (text, item) in enumerate(contexts()):
        if j not in chosen or fold(chosen[j]) == 0:
            continue
        _, ex = integrate(text, item, z)
        if ex is None:
            continue
        i = idx[used]
        a, b = data["ptr"][i : i + 2]
        check(
            np.array_equal(ex[0], data["ids"][a:b]) and np.array_equal(ex[1], data["desc"][i, :5])
        )
        used += 1
        q = normalized(item["question"])
        if q in target_q:
            ad_q.add(q)
        if chosen[j] in target_t:
            ad_t.add(chosen[j])
    check(used == len(idx) == 49942)
    flags = np.array(
        [
            [t in orig_t, q in orig_q, t in ad_t, q in ad_q]
            for t, q in zip(titles, questions, strict=True)
        ],
        bool,
    )
    h = save(HOME / "overlap.npz", dict(flags=flags))
    clean = ~flags.any(1)
    return dict(
        n=len(flags),
        caraway_title=flags[:, 0].sum(),
        caraway_question=flags[:, 1].sum(),
        cumin_title=flags[:, 2].sum(),
        cumin_question=flags[:, 3].sum(),
        clear=int(clean.sum()),
        clear_titles=len(set(np.array(titles)[clean])),
        other_titles=len(set(np.array(titles)[~clean])),
        sha=h,
    )


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "GINGER-PLAN",
        "GINGER-SOURCE-PLAN",
        "GINGER-INPUT-CODE",
        "CUMIN-INPUTS",
        "CUMIN-INPUT-CODE",
        "CARAWAY-SOURCES",
    )
    if action == "verify":
        check_seals("GINGER-INPUTS")
    source, title, question = export()
    print("geometry", source, flush=True)
    overlap = matches(title, question)
    for key, item in (("source", source), ("overlap", overlap)):
        if action == "export":
            write("ginger_" + key, [item])
        check(public(key) == [{k: str(v) for k, v in item.items()}])
    print("verified", action, overlap)


if __name__ == "__main__":
    run(sys.argv[1])
