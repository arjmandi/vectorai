"""Source-side sampling for cross-sentence embeddings, with no questions in the writer."""

import hashlib
import tarfile
from pathlib import Path

import numpy as np

from common import BABI_HASH, CACHE, save_json, verify
from stories import NAMES, Question, parse

ROOT = Path(__file__).resolve().parent
TASKS = (2, 5, 9)


def docs(task, split="train", family="en-10k"):
    path = f"tasks_1-20_v1-2/{family}/qa{task}_{NAMES[task]}_{split}.txt"
    with tarfile.open(verify(CACHE / "babi.tar.gz", BABI_HASH)) as tf:
        with tf.extractfile(path) as f:
            s = -1
            doc = []
            qs = []
            lookup = {}
            for raw in f:
                key, line = raw.decode().strip().split(" ", 1)
                row = int(key)
                if row == 1:
                    if doc:
                        yield tuple(doc), qs
                    s += 1
                    doc = []
                    qs = []
                    lookup = {}
                if "\t" not in line:
                    lookup[row] = len(doc)
                    doc.append(line)
                else:
                    q, a, e = line.split("\t")
                    qs.append(
                        Question(
                            q.strip(),
                            len(doc),
                            a.strip(),
                            tuple(lookup[int(i)] for i in e.split()),
                            s,
                        )
                    )
            if doc:
                yield tuple(doc), qs


def key(doc, canonical=False):
    if canonical:
        groups = [{} for _ in range(3)]
        rows = []
        for line in doc:
            v, p, r, o, b = parse(line)
            row = [v]
            for j, name in zip((0, 1, 2, 0), (p, r, o, b), strict=True):
                row.append(-1 if not name else groups[j].setdefault(name, len(groups[j])))
            rows.append(tuple(row))
        return hashlib.sha256(repr(rows).encode()).hexdigest()
    return hashlib.sha256("\n".join(doc).encode()).hexdigest()


def inventory():
    info = {}
    for task in TASKS:
        out = {}
        for canonical in (False, True):
            seen = set()
            for group, split in [
                ("en", "train"),
                ("en", "test"),
                ("en-10k", "test"),
                ("en-10k", "train"),
            ]:
                items = [d for d, _ in docs(task, split, group)]
                digests = [key(d, canonical) for d in items]
                stats = dict(
                    stories=len(digests),
                    unique=len(set(digests)),
                    available=len(set(digests) - seen),
                    rows=sum(map(len, items)),
                    maximum=max(map(len, items)),
                    mean=np.mean(list(map(len, items))),
                )
                out[f"{int(canonical)}-{group}-{split}"] = stats
                seen.update(digests)
                print(task, canonical, group, split, *stats.values(), flush=True)
        info[task] = out
    save_json(ROOT / "window-inventory.json", info)


if __name__ == "__main__":
    inventory()


def split(task):
    # Entire stories. Keep the 1k training set available only in the training split.
    train = list(docs(task, "train", "en"))
    previous = [*train, *docs(task, "test", "en")]
    seen = {key(d, True) for d, _ in previous}
    fresh = []
    for d, qs in docs(task):
        k = key(d, True)
        if k not in seen:
            fresh.append((d, qs))
            seen.add(k)
    assert len(fresh) == 1800
    rng = np.random.default_rng(945963 + task)
    fresh = [fresh[i] for i in rng.permutation(len(fresh))]
    return {
        "train": [*train, *fresh[:200]],
        "dev": fresh[200:264],
        **{i: fresh[264 + i * 64 : 264 + (i + 1) * 64] for i in range(24)},
    }


def index():
    return {t: split(t) for t in TASKS}


def anchor(task, doc, rng):
    # Queries are generated *only* for scoring, at positions fixed by the source events.
    from interpreter import RECIPIENTS, ROOMS, answer

    f = list(map(parse, doc))
    options = []
    if task == 2:
        for i, r in enumerate(f):
            if r.verb == "get":
                homes = [j for j in range(i) if f[j].person == r.person and f[j].verb == "place"]
                if homes:
                    options.append((i, homes[-1]))
                for j in range(i + 1, len(f)):
                    if f[j].item == r.item and f[j].verb in ("drop", "get"):
                        break
                    if f[j].person == r.person and f[j].verb == "place":
                        options.append((i, j))
    else:
        options = [(i, i) for i, r in enumerate(f) if task == 9 or r.verb == "give"]
    assert options, (task, doc)
    i, j = options[int(rng.integers(len(options)))]
    line = f[j]
    revised = list(doc)
    if task == 2:
        old = line.room
        alt = ROOMS[(ROOMS.index(old) + int(rng.integers(1, len(ROOMS)))) % len(ROOMS)]
        revised[j] = doc[j].replace(old, alt)
        q = f"Where is the {f[i].item}?"
        support = (i, j)
    elif task == 5:
        old = line.person
        alt = line.recipient
        assert old in RECIPIENTS and alt in RECIPIENTS
        # A bijection keeps the entire story consistent including subsequent transfers.
        revised = [
            " ".join(alt if w == old else old if w == alt else w for w in sent[:-1].split()) + "."
            for sent in doc
        ]
        q = f"Who gave the {line.item}?"
        support = (i,)
    else:
        positive = line.verb == "place"
        old, alt = ("yes", "no") if positive else ("no", "yes")
        verb = "is not" if positive else "is"
        revised[j] = f"{line.person} {verb} in the {line.room}."
        q = f"Is {line.person} in the {line.room}?"
        support = (j,)
    before = answer(f, q, max(i, j) + 1)
    after = answer(list(map(parse, revised)), q, max(i, j) + 1)
    assert before == (old, support) and after == (alt, support) and old != alt
    return (
        revised,
        Question(q, max(i, j) + 1, old, support, -1),
        Question(q, max(i, j) + 1, alt, support, -1),
    )


def material(data, split_id, version="original"):
    assert version in ("original", "edited")
    lines = []
    benchmarks = []
    pairs = []
    offsets = [0]
    group_id = 0
    for task in TASKS:
        for k, (story, qs) in enumerate(data[task][split_id]):
            base = len(lines)

            def move(q, base=base, group_id=group_id):
                return Question(
                    q.question,
                    q.prefix + base,
                    q.answer,
                    tuple(s + base for s in q.support),
                    group_id,
                )

            if version == "original":
                benchmarks.extend(map(move, qs))
            if split_id != "train":
                rng = np.random.default_rng(
                    [810204, task, k, 55 if split_id == "dev" else split_id]
                )
                edited, q, r = anchor(task, story, rng)
                pairs.append(move(q if version == "original" else r))
                if version == "edited":
                    story = edited
            lines.extend(story)
            group_id += 1
        offsets.append(len(lines))
    return lines, offsets, benchmarks, pairs


def split_receipt(data):
    return {
        str(t): {str(k): [key(doc) for doc, _ in v] for k, v in values.items()}
        for t, values in data.items()
    }
