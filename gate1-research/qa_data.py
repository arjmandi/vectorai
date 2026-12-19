"""Source and grader side only. No question files are needed to decode a record."""

import gzip
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from prose_data import tokenizer

from common import ZOOM, digest, save_json, verify

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "tmp" / "qa"
READER = ZOOM / "tmp" / "reader"
SOURCES = {
    "NewsQA": "66bfb10cab2029bbc7d1afaece20c35fac341b1c179d15b70fde22a207f096ae",
    "TextbookQA": "1e861f197e739ead1947c60fa0917a02205dd48a559502194d7085ccd8608b64",
    "DuoRC.ParaphraseRC": "aeb8b9a31044be2ba3d62a456d61b2d447ff76dabe6fa77260b6efed0fb4c010",
}
MODEL = {
    "config.json": "688d980e03e028843d378fb3bf9919dc4b677b24e2a6ef37c97815d5c056151b",
    "model.safetensors": "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
MANIFEST = ROOT / "qa-split.json"
WINDOW = 128
TRAIN = 131072


@dataclass
class Source:
    text: str
    ids: np.ndarray
    question_rows: list
    uid: str
    group: int = -1


def checked_model():
    for k, v in MODEL.items():
        verify(READER / k, v)
    tok = tokenizer()
    assert [tok.id_to_token(i) for i in range(tok.get_vocab_size())] == (
        READER / "vocab.txt"
    ).read_text().splitlines()
    return tok


def target_span(offsets, start, end):
    """MRQA char offsets are inclusive. Require overlap, retain imperfect annotations."""
    left, right = offsets
    a = int(right.searchsorted(start, side="right"))
    b = int(left.searchsorted(end, side="right"))
    if not 0 <= a < b <= len(left):
        return None
    return (a, b)


def documents(name, tok, questions=False):
    """Merge identical normalized sequences. Always keep all answer variants and qids."""
    file = verify(ZOOM / "tmp" / (name + ".jsonl.gz"), SOURCES[name])
    with gzip.open(file, "rt") as f:
        assert json.loads(next(f))["header"]["dataset"] == name
        bank = {}
        for line in f:
            row = json.loads(line)
            text = row["context"]
            enc = tok.encode(text, add_special_tokens=False)
            ids = np.array(enc.ids, dtype="<u2")
            hv = hashlib.sha256(ids.tobytes()).hexdigest()
            if hv not in bank:
                bank[hv] = Source(text, ids, [], hv)
            doc = bank[hv]
            if questions:
                offsets = np.array(enc.offsets).T.copy()
                for q in row["qas"]:
                    spans = set()
                    for obj in q["detected_answers"]:
                        for a, b in obj["char_spans"]:
                            coord = target_span(offsets, a, b)
                            if coord is not None:
                                spans.add(coord)
                    doc.question_rows.append(
                        dict(
                            question=q["question"],
                            qid=q["qid"],
                            spans=sorted(spans),
                            answers=q["answers"],
                        )
                    )
    return list(bank.values())


def components(docs, n=24):
    # Transitive grouping of overlapping source fragments.
    p = np.arange(len(docs))

    def root(i):
        while p[i] != i:
            p[i] = p[p[i]]
            i = int(p[i])
        return i

    seen = {}
    for i, doc in enumerate(docs):
        s = doc.ids.tobytes()
        for k in range(0, len(s) - 2 * n + 1, 2):
            word = s[k : k + n * 2]
            j = seen.setdefault(word, i)
            if j != i:
                a, b = root(i), root(j)
                if a != b:
                    p[max(a, b)] = min(a, b)
    for i, doc in enumerate(docs):
        doc.group = root(i)


def cohorts(tok, questions=False):
    books = documents("TextbookQA", tok, questions)
    films = documents("DuoRC.ParaphraseRC", tok, questions)
    train = documents("NewsQA", tok, False)
    components(books + films + train)
    used = {d.group for d in books + films}
    assert not {d.group for d in books} & {d.group for d in films}
    training = []
    budget = 0
    for d in train:
        if d.group in used:
            continue
        training.append(d)
        budget += len(d.ids)
        if budget >= TRAIN:
            break
    assert budget >= TRAIN
    dev = {d.group for d in books[:12]}
    return dict(
        train=training,
        dev=[d for d in books if d.group in dev],
        test=[d for d in books if d.group not in dev],
        transfer=films,
    )


def freeze(samples):
    receipt = dict(sources=SOURCES, encoder=MODEL, window=WINDOW, training=TRAIN)
    groups = defaultdict(set)
    for name, lst in samples.items():
        group = {d.group for d in lst}
        for g in group:
            groups[g].add(name)
        receipt[name] = [
            dict(uid=d.uid, n=len(d.ids), source=d.group, bytes=len(d.text.encode())) for d in lst
        ]
        print(
            name,
            len(lst),
            len(group),
            sum(len(d.ids) for d in lst),
            sum(len(d.text.encode()) for d in lst),
            max(len(d.ids) for d in lst),
            flush=True,
        )
    assert all(len(entry) == 1 for entry in groups.values())
    if MANIFEST.is_file():
        assert receipt == json.loads(MANIFEST.read_text())
    else:
        save_json(MANIFEST, receipt)
    return digest(MANIFEST)


if __name__ == "__main__":
    print(freeze(cohorts(checked_model())))
