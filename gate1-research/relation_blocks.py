"""One record per collection of natural relations. Grader offsets are private to the evaluator."""

import hashlib
import json
from collections import defaultdict

import numpy as np
from drop_data import align, inventory
from qa_data import Source
from relation_data import split
from surface_fit import ROOT, checked, encode

from common import save_json

BREAK = "\n\n"
TARGET = 1280
MAXIMUM = 1380
MANIFEST = ROOT / "relation-blocks.json"


def cut(lengths, target=TARGET, bound=MAXIMUM):
    """Minimum squared length deviation at fixed count. Never divide an overlap group."""
    lengths = np.asarray(lengths, dtype=int)
    if not len(lengths) or np.any(lengths <= 0):
        raise ValueError("Invalid group sizes")
    ends = np.r_[0, np.cumsum(lengths + 2)]
    n = len(lengths)
    blocks = max(1, int(np.rint((ends[-1] - 2) / target)))
    inf = 10**14
    loss = np.full(n + 1, inf, dtype=np.int64)
    loss[0] = 0
    history = []
    # Additive byte-pair counts give a geometry estimate only. Retokenize every final record.
    for _ in range(blocks):
        v = np.full(n + 1, inf, dtype=np.int64)
        predecessor = np.full(n + 1, -1, int)
        for j in range(1, n + 1):
            lo = np.searchsorted(ends, ends[j] - bound - 2)
            if lo >= j:
                continue
            cost = loss[lo:j] + (ends[j] - ends[lo:j] - 2 - target) ** 2
            k = int(cost.argmin())
            if cost[k] < inf:
                predecessor[j] = lo + k
                v[j] = cost[k]
        loss = v
        history.append(predecessor)
    if loss[n] >= inf:
        raise ValueError("Group does not fit the rate bound")
    points = [n]
    for pred in history[::-1]:
        points.append(int(pred[points[-1]]))
    assert points[-1] == 0
    return list(zip(points[:0:-1], points[-2::-1], strict=True))


def combine(tok, docs, number):
    text = BREAK.join(d.text for d in docs)
    uid = hashlib.sha256(text.encode()).hexdigest()
    questions = []
    offset = 0
    for doc in docs:
        assert text[offset : offset + len(doc.text)] == doc.text
        for row in doc.question_rows:
            changed = []
            for ans in row["detected_answers"]:
                shifted = []
                for a, b in ans["char_spans"]:
                    if not 0 <= a <= b < len(doc.text):
                        raise ValueError("Out-of-range reference")
                    shifted.append([a + offset, b + offset])
                changed.append(dict(text=ans["text"], char_spans=shifted))
            questions.append(
                dict(
                    qid=row["qid"],
                    question=row["question"],
                    answers=row["answers"],
                    detected_answers=changed,
                )
            )
        offset += len(doc.text) + len(BREAK)
    return Source(text, encode(tok, text), questions, uid, number)


def partition(tok, seq, scope):
    groups = defaultdict(list)
    for doc in seq:
        groups[doc.group].append(doc)
    grouped = list(groups.values())
    counts = [sum(len(d.ids) for d in ds) + 2 * (len(ds) - 1) for ds in grouped]
    index = []
    out = []
    for i, (a, b) in enumerate(cut(counts)):
        docs = [doc for part in grouped[a:b] for doc in part]
        doc = combine(tok, docs, i)
        assert len(doc.ids) <= MAXIMUM
        out.append(doc)
        index.append([d.uid for d in docs])
    assert sorted(x.uid for x in seq) == sorted(x for block in index for x in block)
    assert sum(len(x.question_rows) for x in seq) == sum(len(x.question_rows) for x in out)
    receipt = inventory(out)
    for row, ids in zip(receipt["rows"], index, strict=True):
        row["sources"] = ids
    receipt["summary"].update(
        passages_in=len(seq),
        groups_in=len(grouped),
        net_positions=sum(len(x.ids) for x in out) - sum(len(x.ids) for x in seq),
        min_words=min(len(x.text.split()) for x in out),
        question_ids=len(set(q["qid"] for d in out for q in d.question_rows)),
        scope=scope,
    )
    return out, receipt


def collection(tok):
    table, _ = split(tok)
    sets = {}
    info = dict(target=TARGET, bound=MAXIMUM, separator=BREAK)
    for scope, sources in table.items():
        sets[scope], info[scope] = partition(tok, sources, scope)
    if MANIFEST.exists():
        assert json.loads(MANIFEST.read_text()) == info
    else:
        save_json(MANIFEST, info)
    return sets, info


if __name__ == "__main__":
    tok = checked()
    sets, info = collection(tok)
    for name in sets:
        print(info[name]["summary"], flush=True)
    # Development references only.
    example = align(tok, sets["dev"][0])
    print(
        "first development questions",
        len(example.question_rows),
        sum(bool(q["spans"]) for q in example.question_rows),
    )
    for q in example.question_rows[:4]:
        print(q["question"][:110], q["answers"][:2], q["spans"][:2])
