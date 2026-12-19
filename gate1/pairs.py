"""Matched semantic edits. No writer has access to the targets of these questions."""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np
from common import CACHE, OUTPUT, digest, save_array, save_json
from hidden import PROJECTION, raw_states
from interpreter import ITEMS, RECIPIENTS, ROOMS, answer
from stories import Question, nbytes, parse

SEED = 747193
SCENES = 512
NAMES = ("Mary", "John", "Sandra", "Daniel")
MOVES = ("went", "went back", "journeyed", "travelled", "moved")
TAKE = ("got", "took", "picked up", "grabbed")
GIVE = ("gave", "handed", "passed")
TOPICS = ("roles", "roles", "negation", "negation", "composition", "composition")


def permutation(rng, values):
    return [values[i] for i in rng.permutation(len(values))]


def scene(rng):
    a, b = permutation(rng, RECIPIENTS)[:2]
    p, q, r, s = permutation(rng, NAMES)
    transfer, o1, o2 = permutation(rng, ITEMS)
    l0, l1, l2, l3, l4, l5 = permutation(rng, ROOMS)
    movement = [MOVES[rng.integers(len(MOVES))] for _ in range(4)]
    verb = GIVE[rng.integers(len(GIVE))]
    pickup = [TAKE[rng.integers(len(TAKE))] for _ in range(2)]
    # Random linear extension of the two-moves, two-pickups, two-moves order.
    chronological = sum(
        (permutation(rng, block) for block in (("x0", "x1"), ("p0", "p1"), ("m0", "m1"))), []
    )
    blocks = permutation(rng, ["give", "n0", "n1"] + ["chain"] * 6)
    order = [chronological.pop(0) if k == "chain" else k for k in blocks]
    index = {k: order.index(k) for k in order}
    negative = bool(rng.integers(2))
    role_first = bool(rng.integers(2))
    pickup_first = bool(rng.integers(2))
    result = []
    for side in (0, 1):
        donor, recipient = (a, b) if role_first ^ side else (b, a)
        person, other = (p, q) if pickup_first ^ side else (q, p)
        deny = negative ^ side
        m0, m1 = (("m0", l2), ("m1", l3)) if person == p else (("m1", l3), ("m0", l2))
        facts = {
            "give": f"{donor} {verb} the {transfer} to {recipient}.",
            "x0": f"{p} {movement[0]} to the {l0}.",
            "x1": f"{q} {movement[1]} to the {l1}.",
            "p0": f"{person} {pickup[0]} the {o1} there.",
            "p1": f"{other} {pickup[1]} the {o2} there.",
            "m0": f"{p} {movement[2]} to the {l2}.",
            "m1": f"{q} {movement[3]} to the {l3}.",
            "n0": f"{r} is {'not ' if deny else ''}in the {l4}.",
            "n1": f"{s} is {'' if deny else 'not '}in the {l5}.",
        }
        qs = [
            (f"Who gave the {transfer}?", donor, ("give",)),
            (f"Who received the {transfer}?", recipient, ("give",)),
            (f"Is {r} in the {l4}?", "no" if deny else "yes", ("n0",)),
            (f"Is {s} in the {l5}?", "yes" if deny else "no", ("n1",)),
            (f"Where is the {o1}?", m0[1], ("p0", m0[0])),
            (f"Where is the {o2}?", m1[1], ("p1", m1[0])),
        ]
        result.append(
            (
                [facts[k] for k in order],
                [(t, y, tuple(index[k] for k in evidence)) for t, y, evidence in qs],
            )
        )
    return result


def generate(count=SCENES):
    rng = np.random.default_rng(SEED)
    texts = [[], []]
    requests = [[], []]
    for i in range(count):
        result = scene(rng)

        def bag(z):
            return Counter(" ".join(z).replace(".", " .").split())

        a, b = result
        assert bag(a[0]) == bag(b[0]) and nbytes(a[0]) == nbytes(b[0])
        assert all(q[0] == r[0] and q[1] != r[1] for q, r in zip(a[1], b[1], strict=True))
        for side, (lines, queries) in enumerate(result):
            start = len(texts[side])
            texts[side].extend(lines)
            for q, label, ids in queries:
                trace = tuple(k + start for k in ids)
                requests[side].append(Question(q, start + 9, label, trace, i))
    for doc, qs in zip(texts, requests, strict=True):
        facts = list(map(parse, doc))
        assert len(qs) == count * 6 and len(doc) == count * 9
        for req in qs:
            pred = answer(facts, req.question, req.prefix)
            if (pred.answer, pred.evidence) != (req.answer, req.support):
                raise ValueError(f"Incorrect fixture at scene {req.story}")
    return texts, requests


def path(side):
    return CACHE / f"paired-{side}.npy"


def prepare():
    docs, _ = generate()
    summary = {
        "scene_pairs": SCENES,
        "question_pairs": 6 * SCENES,
        "statements_each": 9 * SCENES,
        "bytes_each": nbytes(docs[0]),
        "cap": (nbytes(docs[0]) * 2 + 99) // 100,
        "sides": [],
    }
    states = raw_states(docs[0] + docs[1])
    with np.load(PROJECTION) as f:
        y = (states - f["center"]) @ f["basis"]
    for side, (doc, target) in enumerate(zip(docs, np.split(y, 2), strict=True)):
        save_array(path(side), target)
        summary["sides"].append(
            {
                "sha256": digest(path(side)),
                "text_digest": hashlib.sha256(("\n".join(doc) + "\n").encode()).hexdigest(),
            }
        )
    save_json(OUTPUT / "paired-inputs.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    prepare()
