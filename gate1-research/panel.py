"""Evaluator only. Materialize frozen statement targets independently of writers."""

import hashlib
import json

import numpy as np
from factor_lab import ROOT, clock

from common import digest, save_json, verify
from hidden import PROJECTION, contextual
from innovation_data import items
from interpreter import answer
from phase_data import Fixture
from stories import parse

SOURCES = tuple(range(32, 48))
ORDERS = ("structured", "edit42", "reordered", "reworded", "independent", "mixed")
LENGTHS = (60, 120, 240, 300, 349, 350, 360, 420)
TMP = ROOT / "tmp" / "panel"


def docs(index):
    d = {v.order: v for v in items(index) if v.order in ORDERS}
    altered = d["edit42"]
    perm = np.random.default_rng(66123 + index).permutation(420)
    d["mixed"] = Fixture(index, "mixed", 420, [altered.parts[i] for i in perm], altered.edits[perm])
    return [d[o] for o in ORDERS]


def materialize():
    TMP.mkdir(exist_ok=True, parents=True)
    vocab = sorted({s for i in SOURCES for d in docs(i) for s in d.sentences()})
    start = clock()
    sha = json.loads(open("results/shared.json").read())[PROJECTION.name]["sha256"]
    with np.load(verify(PROJECTION, sha)) as model:
        z = (contextual(vocab) - model["center"]) @ model["basis"]
    sec = clock() - start
    lookup = dict(zip(vocab, z, strict=True))
    data = {}
    for i in SOURCES:
        for d in docs(i):
            lines = d.sentences()
            facts = [parse(s) for s in lines]
            for q in d.questions():
                pred = answer(facts, q.question, q.prefix)
                assert pred.answer == q.answer and pred.evidence == q.support
            name = TMP / (d.key + ".npy")
            np.save(name, np.stack([lookup[s] for s in lines]))
            raw = ("\n".join(lines) + "\n").encode()
            data[d.key] = dict(
                sha256=digest(name), source=hashlib.sha256(raw).hexdigest(), bytes=len(raw)
            )
    save_json(ROOT / "inputs.json", dict(encoder_batch_s=sec, distinct=len(vocab), sources=data))
    print(len(vocab), sec, len(data))


if __name__ == "__main__":
    materialize()
