"""Read the actual independent prompts and replies. No reference or alignment features."""

import re
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from time import perf_counter

import numpy as np

from src.damage import f1, loss
from src.damage_policy import relatives
from src.data import CACHE, key
from src.turn_brief import SHORT

from .common import tokens, write
from .damage_inputs import records, response
from .volume_data import full

HOME = CACHE / "jury"
PANELS = ("found", "given")
STOP = set(
    (
        "a an the and or that to on of in was were is are be from has had have will there "
        "his her he she they him them it at for by as but this with after before did does "
        "do who what where how why when which while if about into during can would their "
        "its much same some all i your you we and through"
    ).split()
)


def indices(panel):
    slots = list(range(3)) if panel == "found" else list(range(1, 16))
    links = [(slots.index(i), slots.index(j)) for i, j in relatives(panel) if i in slots]
    return slots, np.array(links, int).T


def frac(a, b):
    return float(a / max(1, b))


def content(bag):
    return set(bag).difference(STOP)


def gram(bag, n):
    return {bag[i : i + n] for i in range(len(bag) - n + 1)}


def shape(s, bag):
    n = len(bag)
    return [
        n,
        len(s),
        len(content(bag)),
        frac(len(set(bag)), n),
        frac(sum(w in STOP for w in bag), n),
        frac(len(s), n),
        sum(p[0].isupper() for p in s.split()),
        sum(w.isdigit() for w in bag),
        sum(any(c.isdigit() for c in w) for w in bag),
        s.count(","),
        s.count("."),
        s.count("?"),
        s.count(":"),
        s.count("\n"),
        sum(
            w in ("no", "never", "not", "neither", "nor", "nothing", "none", "without") for w in bag
        ),
        sum(w in ("and", "or") for w in bag),
        *(
            int(k in bag)
            for k in ("because", "both", "first", "last", "only", "but", "then", "also")
        ),
    ]


@dataclass(frozen=True)
class Evidence:
    parts: tuple

    @cached_property
    def counts(self):
        return Counter(w for p in self.parts for w in p)

    @cached_property
    def sets(self):
        return [set(w) for w in self.parts]

    @cached_property
    def pairs(self):
        return set().union(*(gram(p, 2) for p in self.parts))

    @cached_property
    def triples(self):
        return set().union(*(gram(p, 3) for p in self.parts))

    @cached_property
    def padded(self):
        return [" " + " ".join(p) + " " for p in self.parts]

    def cover(self, x):
        words = content(x)
        n = len(words)
        counts = [self.counts[w] for w in words]
        each = [len(w & words) for w in self.sets]
        c = sum(t > 0 for t in counts)
        m = max(each, default=0)
        bigrams = gram(x, 2)
        trigrams = gram(x, 3)
        snippet = " " + " ".join(x) + " "
        return np.array(
            [
                c,
                frac(c, n),
                m,
                frac(m, n),
                n - c,
                c - m,
                min(counts, default=0),
                max(counts, default=0),
                frac(sum(counts), n),
                sum(t > 0 for t in each),
                sum(t == n and n > 0 for t in each),
                frac(sum(t > 0 for t in each), len(each)),
                frac((Counter(x) & self.counts).total(), len(x)),
                frac(len(bigrams & self.pairs), len(bigrams)),
                frac(len(trigrams & self.triples), len(trigrams)),
                sum(snippet in p for p in self.padded) if x else 0,
            ],
            float,
        )


@dataclass
class View:
    features: np.ndarray
    passages: Evidence
    answer: tuple
    own: np.ndarray


def observed(question, name, row, cap, expected=None):
    trailer = f"Question. Book is {name}. {question}".rstrip()
    if not row.prompt.startswith(SHORT) or not row.prompt.endswith(trailer):
        raise ValueError("Unexpected question or task")
    body = row.prompt[len(SHORT) : -len(trailer)]
    pieces = body.removesuffix("\n\n").split("\n\n") if body else []
    if (expected is not None and len(pieces) != expected) or not all(
        re.match(r"^\[\d+\] ", p) for p in pieces
    ):
        raise ValueError("Unexpected passage structure")
    passages = Evidence(tuple(tuple(tokens(p.split("] ", 1)[1])) for p in pieces))
    q = tuple(tokens(question))
    x = row.bag
    wc = [len(p) for p in passages.parts]
    wh = ("who", "whom", "whose", "which", "where", "when", "what", "why", "how", "many", "name")
    own = passages.cover(x)
    query = Evidence((q,))
    features = [
        cap,
        row.tokens,
        row.generated,
        row.generated == 80,
        row.abstain,
        not x,
        len(pieces),
        sum(wc),
        max(wc, default=0),
        min(wc, default=0),
        frac(sum(wc), len(wc)),
        *shape(question, q),
        *(q.count(w) for w in wh),
        *(bool(q and q[0] == w) for w in wh),
        *shape(row.text, x),
        *query.cover(x),
        *passages.cover(q),
        *own,
        frac(len(x), len(q)),
        float(f1(x, q)),
        len(content(x) - set(q)),
        len(content(q) - set(x)),
    ]
    return View(np.array(features, float), passages, x, own)


def comparison(a, b):
    old, new = a.answer, b.answer
    risks = (float(loss(old, new)), float(loss(new, old)))
    sim = float(f1(old, new))
    new_in_old = a.passages.cover(new)
    old_in_new = b.passages.cover(old)
    change = [
        sim,
        *risks,
        old == new,
        Counter(old) == Counter(new),
        len(set(old) - set(new)),
        len(set(new) - set(old)),
        len(content(old) - content(new)),
        len(content(new) - content(old)),
        frac(len(old), len(new)),
        frac(len(new), len(old)),
    ]
    v = np.concatenate(
        [
            a.features,
            b.features,
            b.features - a.features,
            change,
            new_in_old,
            old_in_new,
            b.own - new_in_old,
            old_in_new - a.own,
        ]
    )
    return v, sim, *risks


def prepare(panel):
    names = {int(r["book"]): r["title"] for r in records("hop_inventory")}
    questions = {}
    seen = {}

    def query(k):
        j = k // 100000
        if j not in questions:
            questions[j] = full(j)["questions"]
        s = questions[j][k % 100000]
        if seen.setdefault(key(" ".join(tokens(s))), j) != j:
            raise ValueError("Identical normalized questions across held-out works")
        return s, names[j]

    slots, (ii, jj) = indices(panel)
    ids, empty, known, times, single, both, aux = [], [], [], [], [], [], []
    for k, sample in response(panel):
        q, title = query(k)
        views = [
            observed(
                q,
                title,
                sample[j],
                (256, 512, 1536)[j] if panel == "found" else j.bit_count(),
                None if panel == "found" else j.bit_count(),
            )
            for j in slots
        ]
        rows = [comparison(views[i], views[j]) for i, j in zip(ii, jj, strict=True)]
        ids.append(k)
        empty.append([not x.answer for x in views])
        known.append([not sample[j].abstain for j in slots])
        times.append([sample[j].seconds for j in slots])
        single.append([v.features for v in views])
        both.append([v[0] for v in rows])
        aux.append([v[1:] for v in rows])
    if len(set(ids)) != len(ids) or len(questions) != 19:
        raise ValueError("Incomplete panel")
    return dict(
        ids=np.asarray(ids),
        empty=np.asarray(empty),
        known=np.asarray(known),
        seconds=np.asarray(times),
        single=np.asarray(single, np.float32),
        pairs=np.asarray(both, np.float32),
        aux=np.asarray(aux),
    )


def main():
    HOME.mkdir(exist_ok=True)
    stats = []
    for panel in PANELS:
        t = perf_counter()
        data = prepare(panel)
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("Invalid features")
        np.savez(HOME / (panel + ".npz"), **data)
        for k, v in data.items():
            row = dict(
                panel=panel,
                array=k,
                shape="x".join(map(str, v.shape)),
                digest=key(v.tobytes().hex()),
            )
            stats.append(row)
        print(panel, data["single"].shape, data["pairs"].shape, perf_counter() - t, flush=True)
    write("jury_inputs", stats)


if __name__ == "__main__":
    main()
