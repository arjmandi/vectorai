"""Independent held controlled collections with nested edit density."""

import hashlib
import json
from collections import Counter

import numpy as np
from common import CACHE, OUTPUT, digest, save_array, save_csv, verify
from hidden import PROJECTION, raw_states
from interpreter import answer
from phase_data import Fixture, frames, validate
from stories import nbytes, parse

HOME = CACHE / "innovations"
MANIFEST = OUTPUT / "exception-inputs.csv"
INDICES = tuple(range(16, 32))
LEVELS = (4, 21, 42, 84, 168)
ORDER = ("structured", *(f"edit{n}" for n in LEVELS), "reworded", "reordered", "independent")


def reverse(part):
    lines, qs = part
    altered = lines.copy()
    i = qs[0][2][0]
    terms = lines[i].rstrip(".").split()
    terms[0], terms[-1] = terms[-1], terms[0]
    altered[i] = " ".join(terms) + "."
    for j in (2, 3):
        i = qs[j][2][0]
        if " is not in " in lines[i]:
            altered[i] = lines[i].replace(" is not in ", " is in ")
        else:
            altered[i] = lines[i].replace(" is in ", " is not in ")
    for j in (4, 5):
        i = qs[j][2][0]
        donor = lines[qs[9 - j][2][0]].split()[0]
        altered[i] = donor + " " + lines[i].split(" ", 1)[1]
    result = []
    for j, (prompt, old, evidence) in enumerate(qs):
        other = qs[j ^ 1]
        new = other[1]
        assert old != new
        if j >= 4:
            evidence = (evidence[0], other[2][1])
        result.append((prompt, new, evidence))

    def bag(rows):
        return Counter(" ".join(rows).replace(".", " .").split())

    assert bag(altered) == bag(lines)
    return altered, result


def items(index, check=False):
    docs = list(frames(index))
    if check:
        validate(docs)
    data = {t.order: t for t in docs if t.n == 420}
    original = data["structured"]
    flipped = data["exceptions"]
    yield original
    rng = np.random.default_rng(913817 + index)
    rank = np.r_[
        rng.permutation(np.flatnonzero(flipped.edits)),
        rng.permutation(np.flatnonzero(~flipped.edits)),
    ]
    for count in LEVELS:
        mask = np.zeros(420, bool)
        mask[rank[:count]] = True
        parts = [reverse(entry) if mask[i] else entry for i, entry in enumerate(original.parts)]
        if count == 42:
            assert parts == flipped.parts
        doc = Fixture(index, f"edit{count}", 420, parts, mask)
        if check:
            facts = list(map(parse, doc.sentences()))
            assert nbytes(doc.sentences()) == nbytes(original.sentences())
            for q, first in zip(doc.questions(), original.questions(), strict=True):
                out = answer(facts, q.question, q.prefix)
                assert q.question == first.question and (q.answer != first.answer) == mask[q.story]
                assert (q.answer, q.support) == (out.answer, out.evidence)
        yield doc
    for label in ORDER[-3:]:
        yield data[label]


def path(key):
    return HOME / "inputs" / (key + ".npy")


def make():
    vocab = set()
    for i in INDICES:
        for f in items(i):
            vocab.update(f.sentences())
    names = sorted(vocab)
    entry = json.loads((OUTPUT / "shared.json").read_text())
    with np.load(verify(PROJECTION, entry[PROJECTION.name]["sha256"])) as frame:
        z = (raw_states(names) - frame["center"]) @ frame["basis"]
    lookup = {name: t for name, t in zip(names, z, strict=True)}
    rows = []
    for i in INDICES:
        for doc in items(i, True):
            lines = doc.sentences()
            y = np.stack([lookup[s] for s in lines])
            dest = path(doc.key)
            save_array(dest, y)
            rows.append(
                dict(
                    input=doc.key,
                    index=i,
                    order=doc.order,
                    edits=int(doc.edits.sum()),
                    positions=len(lines),
                    questions=len(doc.questions()),
                    bytes=nbytes(lines),
                    source_sha256=hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest(),
                    sha256=digest(dest),
                )
            )
        print(i, flush=True)
    save_csv(MANIFEST, rows)


if __name__ == "__main__":
    make()
