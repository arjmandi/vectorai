"""Only passage, question and overlap inventory. No labels enter the reader."""

import gzip
import hashlib
import json
from collections import defaultdict

from drop_data import inventory, union
from qa_data import Source
from surface_fit import ROOT, checked, encode, parts, training

from common import ZOOM, save_json, verify

SHA = "845668398356208246605fa1f363de63b45848c946d56514edcc8d00d12530ea"
MANIFEST = ROOT / "relation-split.json"


def rows():
    file = verify(ZOOM / "tmp" / "RelationExtraction.jsonl.gz", SHA)
    with gzip.open(file, "rt") as source:
        head = json.loads(next(source))["header"]
        assert head["dataset"] == "RelationExtraction"
        for line in source:
            yield json.loads(line)


def merge(docs):
    union(docs)
    parent = list(range(len(docs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for doc in docs:
        for q in doc.question_rows:
            name = " ".join(q["question"].casefold().split())
            old = seen.setdefault(name, doc.group)
            a, b = find(doc.group), find(old)
            if a != b:
                parent[max(a, b)] = min(a, b)
    for doc in docs:
        doc.group = find(doc.group)


def grouped(tok):
    table = {}
    for row in rows():
        text = row["context"]
        uid = hashlib.sha256(text.encode()).hexdigest()
        if uid not in table:
            table[uid] = Source(text, encode(tok, text), [], uid)
        else:
            assert text == table[uid].text
        table[uid].question_rows.extend(row["qas"])
    docs = list(table.values())
    merge(docs)
    order = defaultdict(list)
    for d in docs:
        order[d.group].append(d.uid)
    groups = sorted(order, key=lambda g: min(order[g]))
    seen = set(groups[: (len(groups) + 4) // 5])
    return dict(
        dev=[d for d in docs if d.group in seen], held=[d for d in docs if d.group not in seen]
    )


def split(tok):
    sets = grouped(tok)
    known = set(parts(training(tok)))
    out = dict(sha=SHA)
    for name, docs in sets.items():
        data = inventory(docs)
        data["summary"].update(
            max_group=max(sum(a.group == g for a in docs) for g in set(d.group for d in docs)),
            prior_overlap=sum(not known.isdisjoint(parts(d.ids)) for d in docs),
            shorter_than_24=sum(len(d.ids) < 24 for d in docs),
        )
        out[name] = data
    if MANIFEST.exists():
        assert json.loads(MANIFEST.read_text()) == out
    else:
        save_json(MANIFEST, out)
    return sets, out


if __name__ == "__main__":
    _, summary = split(checked())
    for name in ("dev", "held"):
        print(name, summary[name]["summary"], flush=True)
