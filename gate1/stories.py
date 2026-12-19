"""Writer-side public data. Keep test questions, labels and proof traces out of fits."""

import tarfile
from dataclasses import dataclass

import numpy as np
from common import BABI_HASH, CACHE, verify
from interpreter import FIELDS, ITEMS, PEOPLE, ROOMS, Fact

NAMES = {2: "two-supporting-facts", 5: "three-arg-relations", 9: "simple-negation"}
TEST_BYTES = {2: 130613, 5: 153630, 9: 58417}


@dataclass(frozen=True)
class Question:
    question: str
    prefix: int
    answer: str
    support: tuple
    story: int


def lines(task, split):
    if split not in ("train", "test"):
        raise ValueError("Unknown split")
    name = f"tasks_1-20_v1-2/en/qa{task}_{NAMES[task]}_{split}.txt"
    with tarfile.open(verify(CACHE / "babi.tar.gz", BABI_HASH)) as tf:
        with tf.extractfile(name) as f:
            for raw in f:
                sid, line = raw.decode().strip().split(" ", 1)
                yield int(sid), line


def text(task, split):
    doc = [line for _, line in lines(task, split) if "\t" not in line]
    if split == "test":
        assert nbytes(doc) == TEST_BYTES[task]
    return doc


def nbytes(doc):
    return len(("\n".join(doc) + "\n").encode())


def questions(task, split):
    """For evaluation only. Never sent to a writer."""
    story, n, lookup, qs = -1, 0, {}, []
    for sid, line in lines(task, split):
        if sid == 1:
            story += 1
            lookup = {}
        if "\t" in line:
            question, label, positions = line.split("\t")
            ids = tuple(lookup[int(i)] for i in positions.split())
            qs.append(Question(question.strip(), n, label.strip(), ids, story))
        else:
            lookup[sid] = n
            n += 1
    assert len(qs) == 1000 and story == 199
    return qs


def group_ids(task, split):
    ids, story = [], -1
    for sid, line in lines(task, split):
        story += int(sid == 1)
        if "\t" not in line:
            ids.append(story)
    return np.array(ids)


def parse(line):
    """Symbolic supervision on training clauses and independent truth for scoring."""
    words = line.rstrip(".").split()
    person, verb = words[:2]
    assert person in PEOPLE
    if words[-1] in ROOMS:
        return Fact("deny" if ("not" in words or "no" in words) else "place", person, words[-1])
    (item,) = [w for w in words if w in ITEMS]
    if verb in ("got", "grabbed", "picked", "took"):
        return Fact("get", person, item=item)
    if verb in ("left", "discarded", "dropped", "put"):
        return Fact("drop", person, item=item)
    if verb in ("handed", "passed", "gave"):
        return Fact("give", person, item=item, recipient=words[-1])
    raise ValueError("Unknown clause")


def attributes(lines):
    return np.asarray(
        [
            [
                float(value == name)
                for names, value in zip(FIELDS, parse(line), strict=True)
                for name in names
            ]
            for line in lines
        ]
    )
