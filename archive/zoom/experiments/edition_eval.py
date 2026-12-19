"""Write, read, revise and verify exact spans in two earlier books and a short original example."""

import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from src.book import Edition, paragraphs
from src.book import write as compile_book
from src.data import CACHE, OUT, ROOT
from src.net import Net
from src.planner import Planner
from src.read import SpanReader

from .common import score, write
from .evidence_data import papers

EXAMPLE_TITLE = "An evening collection point for library books"
QUESTIONS = [
    ("When does the trial run?", "Fridays during the autumn term"),
    ("What must stay in the reading room?", "Reference books and manuscripts"),
    ("Where can readers enter if they cannot use the stairs?", "the courtyard"),
    ("When will the south collection point open?", "after an accessibility inspection"),
    ("What is the exact opening date for the south collection point?", None),
    ("What must a reader show to collect a bag?", "a library card"),
]


def run():
    enc = Net("bge")
    span = SpanReader()
    model = Planner()
    quality = []
    effects = []
    diagnostics = []
    answers = []
    demo = {}
    with (ROOT.parent / "bookfield/data/questions.tsv").open() as f:
        refs = list(csv.DictReader(f, delimiter="\t"))
    books = papers("novels")
    for tag in ["example", "alice", "oz"]:
        if tag == "example":
            text = (ROOT / "examples/route.txt").read_bytes().decode("utf-8")
            docs = paragraphs(text)
            title = EXAMPLE_TITLE
            questions = [q for q, _ in QUESTIONS]
            targets = [x for _, x in QUESTIONS]
            gold = [{0}, {1}, {1}, {2}, set(), {1}]
        else:
            row = next(b for b in books if b.id == tag)
            # The input for this test is the previous normalized passage sequence.
            docs = [s + "\n\n" for s in row.docs]
            text = "".join(docs)
            title = {
                "alice": "Alice's Adventures in Wonderland",
                "oz": "The Wonderful Wizard of Oz",
            }[tag]
            questions = row.requests
            gold = row.gold
            targets = [v["reference"] for v in refs if v["book"] == tag]
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            fn = Path(folder) / "source.vzb"
            nxt = Path(folder) / "updated.vzb"
            t = time.perf_counter()
            cfg = compile_book(fn, docs, title, enc, model=model)
            t1 = time.perf_counter()
            book = Edition(fn)
            book.attach(enc, span)
            t2 = time.perf_counter()
            assert book.zoom(3)["text"] == text
            counts = {}
            views = []
            prev = set()
            for k in range(3):
                x = book.zoom(k)
                spans = {tuple(t) for t in x["spans"]}
                assert prev <= spans
                prev = spans
                assert x["text"] == " ".join(text[a:b] for a, b in x["spans"])
                for mode in ["direct", "learned", "reference", "samples"]:
                    assert book.zoom(k, mode, 2)["spans"] == x["spans"]
                counts[f"words_{k}"] = x["words"]
                views.append(x)
            citations = []
            for method in ["fixed1", "two-1.7", "protect", "fixed8", "decline"]:
                t3 = time.perf_counter()
                result = book.ask(
                    questions,
                    "two-1.7" if method == "decline" else method,
                    8.75 if method == "decline" else None,
                    expect="text",
                )
                elapsed = time.perf_counter() - t3
                rows = []
                for j, (q, target, need, v) in enumerate(
                    zip(questions, targets, gold, result, strict=True)
                ):
                    cite = v["citation"]
                    if cite:
                        assert book.verify(cite)
                        assert not book.verify(dict(cite, quote=cite["quote"] + "!"))
                        citations.append(cite)
                    if method == "two-1.7" and tag == "example":
                        answers.append({**v, "question": q, "target": target})
                    hit = v["passage"] in need and bool(cite)
                    overlap = score(v["answer"], [target])[1] if target else float(not cite)
                    rows.append(
                        dict(
                            book=tag,
                            method=method,
                            i=j,
                            reference=int(bool(target)),
                            hit=int(hit),
                            f1=overlap,
                            abstain=int(not cite),
                            reads=v["reads"],
                            exact_quote=int(bool(cite)),
                            pid=v["passage"],
                        )
                    )
                quality.extend(rows)
                a = [r for r in rows if r["reference"]]
                diagnostics.append(
                    dict(
                        book=tag,
                        method=method,
                        n=len(a),
                        seconds=elapsed,
                        sum_reads=sum(r["reads"] for r in rows),
                        request_count=len(rows),
                        hits=sum(r["hit"] for r in a),
                        mean_f1=np.mean([r["f1"] for r in a]),
                        abstained=sum(r["abstain"] for r in rows),
                        verified=sum(r["exact_quote"] for r in rows),
                        declined_unknown=sum(1 - r["reference"] for r in rows if r["abstain"]),
                    )
                )
            updated = docs.copy()
            if tag == "example":
                updated[2] = updated[2].replace("south", "west")
                assert updated[2] != docs[2]
                demo = dict(views=views, qa=answers, edition=book.id, source=text)
                dest = OUT / "library.vzb"
                if dest.exists():
                    old = Edition(dest)
                    if old.id != book.id:
                        raise ValueError("A different example edition is already present")
                else:
                    with dest.open("xb") as f:
                        f.write(fn.read_bytes())
                (OUT / "library-citations.json").write_text(
                    json.dumps([v["citation"] for v in answers if v["citation"]], indent=2) + "\n"
                )
                (OUT / "library-example.json").write_text(json.dumps(demo, indent=2) + "\n")
            else:
                updated[-1] += "An editorial note records this change to the example edition.\n"
            start = time.perf_counter()
            revision = compile_book(nxt, updated, title, enc, previous=fn, model=model)
            end = time.perf_counter()
            revised = Edition(nxt)
            assert all(not revised.verify(x) for x in citations)
            assert revised.zoom(3)["text"] == "".join(updated)
            assert revision["encoded"] == 1 and revision["reused"] == len(docs) - 1
            effects.append(
                dict(
                    book=tag,
                    source_bytes=len(text.encode()),
                    bytes=cfg["bytes"],
                    passages=len(docs),
                    encoded=cfg["encoded"],
                    rounds=cfg["rounds"],
                    write_s=t1 - t,
                    load_s=t2 - t1,
                    update_s=end - start,
                    reused=revision["reused"],
                    reencoded=revision["encoded"],
                    verified=len(citations),
                    old_rejected=len(citations),
                    **counts,
                )
            )
            print(tag, diagnostics[-4], effects[-1], flush=True)
    write("editions", effects)
    write("edition_qa", diagnostics)
    write("edition_answers", quality)


if __name__ == "__main__":
    run()
