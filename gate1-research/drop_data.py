"""Case-sensitive MRQA inventory. No answer lookup enters a writer or reader."""

import hashlib
import json

import numpy as np
from qa_data import Source, target_span
from surface_fit import DATA, ROOT, checked, encode, parts, rows

from common import save_json

MANIFEST = ROOT / "drop-split.json"
DEVELOP = 16


def union(documents):
    parent = list(range(len(documents)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}

    def join(key, i):
        j = seen.setdefault(key, i)
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for i, doc in enumerate(documents):
        for run in parts(doc.ids):
            join(run, i)
        words = doc.text.casefold().split()
        for k in range(len(words) - 15):
            join(tuple(words[k : k + 16]), i)
        join(" ".join(words), i)

    for i, doc in enumerate(documents):
        doc.group = find(i)


def batches(tok):
    table = {}
    for item in rows("DROP"):
        text = item["context"]
        uid = hashlib.sha256(text.encode()).hexdigest()
        if uid not in table:
            table[uid] = Source(text, encode(tok, text), [], uid)
        else:
            assert text == table[uid].text
        table[uid].question_rows.extend(item["qas"])
    docs = list(table.values())
    union(docs)
    first = set(list(dict.fromkeys(d.group for d in docs))[:DEVELOP])
    return dict(
        dev=[d for d in docs if d.group in first], held=[d for d in docs if d.group not in first]
    )


def align(tok, doc):
    enc = tok.encode(doc.text, add_special_tokens=False)
    assert np.array_equal(enc.ids, doc.ids)
    offsets = np.asarray(enc.offsets).T.copy()
    prompts = []
    for q in doc.question_rows:
        matches = set()
        for ans in q["detected_answers"]:
            for start, end in ans["char_spans"]:
                ij = target_span(offsets, start, end)
                if ij is not None:
                    matches.add(ij)
        prompts.append(
            dict(question=q["question"], qid=q["qid"], spans=sorted(matches), answers=q["answers"])
        )
    return Source(doc.text, doc.ids, prompts, doc.uid, doc.group)


def inventory(seq):
    lengths = np.array([len(d.ids) for d in seq])
    sizes = np.array([len(d.text.encode()) for d in seq])
    words = np.array([len(d.text.split()) for d in seq])
    questions = np.array([len(d.question_rows) for d in seq])
    summary = dict(
        passages=len(seq),
        groups=len(set(d.group for d in seq)),
        pieces=int(lengths.sum()),
        questions=int(questions.sum()),
        raw_bytes=int(sizes.sum()),
        sizes=np.percentile(sizes, [0, 10, 50, 90, 100]).tolist(),
        lengths=np.percentile(lengths, [0, 10, 50, 90, 100]).tolist(),
        supply={str(n): int(questions[words >= n].sum()) for n in (48, 112, 224)},
    )
    return dict(
        summary=summary,
        rows=[
            dict(
                uid=d.uid,
                group=d.group,
                n=len(d.ids),
                size=len(d.text.encode()),
                words=len(d.text.split()),
                queries=len(d.question_rows),
            )
            for d in seq
        ],
    )


def split(tok):
    s = batches(tok)
    spec = dict(data=DATA["DROP"], dev=inventory(s["dev"]), held=inventory(s["held"]))
    if MANIFEST.is_file():
        assert json.loads(MANIFEST.read_text()) == spec
    else:
        save_json(MANIFEST, spec)
    return s, spec


if __name__ == "__main__":
    _, spec = split(checked())
    for name in ("dev", "held"):
        print(name, spec[name]["summary"], flush=True)
