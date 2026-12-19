"""Controlled factorial stress data. Roles, timing and wording are evaluator-only."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
from common import CACHE, OUTPUT, digest, save_array, save_csv, verify
from hidden import PROJECTION, raw_states
from interpreter import ITEMS, RECIPIENTS, ROOMS, answer
from pairs import GIVE, MOVES, NAMES, TAKE, permutation, scene
from stories import Question, nbytes, parse

SEED = 847121
REPEATS = 16
EXTENTS = (60, 120, 240, 420)
ORDERS = ("structured", "reordered", "exceptions", "reworded", "independent")
HOME = CACHE / "phase"
MANIFEST = OUTPUT / "phase-inputs.csv"


@dataclass
class Fixture:
    index: int
    order: str
    n: int
    parts: list
    edits: np.ndarray

    @property
    def key(self):
        return f"{self.index:02d}-{self.order}-{self.n}"

    def sentences(self):
        return [s for rows, _ in self.parts for s in rows]

    def questions(self):
        return [
            Question(prompt, 9 * (j + 1), target, tuple(i + 9 * j for i in proof), j)
            for j, (_, qs) in enumerate(self.parts)
            for prompt, target, proof in qs
        ]


def cycle(a, k):
    return a[k:] + a[:k]


def frames(index):
    rng = np.random.default_rng(SEED + index)
    givers = permutation(rng, RECIPIENTS)
    names = permutation(rng, NAMES)
    items = permutation(rng, ITEMS)
    rooms = permutation(rng, ROOMS)
    deny = rng.permutation([True, False, True, False, bool(rng.integers(2))])
    order_a, order_b, order_c = (
        permutation(rng, p) for p in (("x0", "x1"), ("p0", "p1"), ("m0", "m1"))
    )
    chronological = order_a + order_b + order_c
    order = [
        chronological.pop(0) if k == "c" else k
        for k in permutation(rng, ["give", "n0", "n1"] + ["c"] * 6)
    ]
    pos = {name: k for k, name in enumerate(order)}
    styles = []
    while len(styles) < 7:
        trial = tuple(
            str(rng.choice(values)) for values in (GIVE, MOVES, MOVES, MOVES, MOVES, TAKE, TAKE)
        )
        if trial not in styles:
            styles.append(trial)
    phases = [rng.permutation(n) for n in (4, 3, 5, 7)]

    def at(j, flip=False, change=0):
        i, o, shift, w = (int(seq[j % len(seq)]) for seq in phases)
        a, b = cycle(givers, i)[:2]
        p, q, r, s = cycle(names, i)
        item, u, v = cycle(items, o)
        l0, l1, l2, l3, l4, l5 = cycle(rooms[:5], shift) + rooms[5:]
        negative = bool(deny[shift]) ^ flip
        give, x0, x1, m0, m1, t0, t1 = styles[(w + change) % 7]
        if flip:
            a, b = b, a
        person, other = (q, p) if flip else (p, q)
        d = {
            "give": f"{a} {give} the {item} to {b}.",
            "x0": f"{p} {x0} to the {l0}.",
            "x1": f"{q} {x1} to the {l1}.",
            "p0": f"{person} {t0} the {u} there.",
            "p1": f"{other} {t1} the {v} there.",
            "m0": f"{p} {m0} to the {l2}.",
            "m1": f"{q} {m1} to the {l3}.",
            "n0": f"{r} is {'not ' if negative else ''}in the {l4}.",
            "n1": f"{s} is {'' if negative else 'not '}in the {l5}.",
        }
        qs = [
            (f"Who gave the {item}?", a, ("give",)),
            (f"Who received the {item}?", b, ("give",)),
            (f"Is {r} in the {l4}?", "no" if negative else "yes", ("n0",)),
            (f"Is {s} in the {l5}?", "yes" if negative else "no", ("n1",)),
            (f"Where is the {u}?", l3 if flip else l2, ("p0", "m1" if flip else "m0")),
            (f"Where is the {v}?", l2 if flip else l3, ("p1", "m0" if flip else "m1")),
        ]
        return ([d[k] for k in order], [(t, y, tuple(pos[k] for k in ids)) for t, y, ids in qs])

    count = EXTENTS[-1]
    blocks = [at(i) for i in range(count)]
    for size in EXTENTS:
        edits = np.zeros(size, bool)
        yield Fixture(index, ORDERS[0], size, blocks[:size], edits)
        yield Fixture(index, ORDERS[1], size, [blocks[i] for i in rng.permutation(size)], edits)
    mask = np.zeros(count, bool)
    mask[rng.choice(count, size=count // 10, replace=False)] = True
    yield Fixture(index, ORDERS[2], count, [at(i, bool(mask[i])) for i in range(count)], mask)
    yield Fixture(index, ORDERS[3], count, [at(i, change=1) for i in range(count)], edits)
    yield Fixture(index, ORDERS[4], count, [scene(rng)[0] for _ in range(count)], edits)


def validate(fixtures):
    index = {(f.order, f.n): f for f in fixtures}
    for size in EXTENTS:
        a, b = (index[(order, size)] for order in ORDERS[:2])
        assert Counter(tuple(s) for s, _ in a.parts) == Counter(tuple(s) for s, _ in b.parts)
    n = EXTENTS[-1]
    clean, edit, rewritten = (
        index[(order, n)] for order in ("structured", "exceptions", "reworded")
    )
    for j in range(n):
        a, b, c = (d.parts[j] for d in (clean, edit, rewritten))
        assert a[1] == c[1] and a[0] != c[0]
        assert list(map(parse, a[0])) == list(map(parse, c[0]))
        assert Counter(" ".join(a[0]).replace(".", " .").split()) == Counter(
            " ".join(b[0]).replace(".", " .").split()
        )
        for qa, qb in zip(a[1], b[1], strict=True):
            assert qa[0] == qb[0] and (qa[1] != qb[1]) == edit.edits[j]
    for f in fixtures:
        rows = f.sentences()
        facts = list(map(parse, rows))
        questions = f.questions()
        assert len(rows) == f.n * 9 and len(questions) == f.n * 6
        for req in questions:
            pred = answer(facts, req.question, req.prefix)
            if (pred.answer, pred.evidence) != (req.answer, req.support):
                raise ValueError(f"Incorrect fixture at scene {req.story}")


def path(key):
    return HOME / "inputs" / (key + ".npy")


def make():
    vocab = set()
    for i in range(REPEATS):
        for f in frames(i):
            vocab.update(f.sentences())
    names = sorted(vocab)
    entry = json.loads((OUTPUT / "shared.json").read_text())
    with np.load(verify(PROJECTION, entry[PROJECTION.name]["sha256"])) as frame:
        z = (raw_states(names) - frame["center"]) @ frame["basis"]
    lookup = {name: t for name, t in zip(names, z, strict=True)}
    rows = []
    for i in range(REPEATS):
        fixtures = list(frames(i))
        validate(fixtures)
        for f in fixtures:
            doc = f.sentences()
            dest = path(f.key)
            save_array(dest, np.array([lookup[s] for s in doc]))
            rows.append(
                dict(
                    key=f.key,
                    index=i,
                    order=f.order,
                    scenes=f.n,
                    statements=len(doc),
                    words=len(" ".join(doc).split()),
                    bytes=nbytes(doc),
                    distinct_clauses=len(set(doc)),
                    distinct_scenes=len({tuple(t) for t, _ in f.parts}),
                    distinct_facts=len({tuple(map(parse, t)) for t, _ in f.parts}),
                    questions=6 * f.n,
                    source_sha256=hashlib.sha256(("\n".join(doc) + "\n").encode()).hexdigest(),
                    sha256=digest(dest),
                )
            )
        print(i, flush=True)
    save_csv(MANIFEST, rows)


if __name__ == "__main__":
    make()
