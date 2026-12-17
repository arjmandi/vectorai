"""Reference-free occurrence features for a prefix of already purchased replies."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .lily import occurrences

POLAR = set(
    "not no never cannot neither nor nothing without nowhere nobody unless dont didnt couldnt doesnt wont wouldnt isnt arent wasnt werent".split()
)
LINK = set(
    "because so but although if while despite whereas unless after instead only before either both then until".split()
)
ASK = "who whom whose which what how when where why many name".split()
STEPS = 4


def div(a, b):
    return a / max(1, b)


@dataclass
class Seen:
    msg: object
    view: object

    @cached_property
    def answer(self):
        return tuple(self.view.answer)

    @cached_property
    def evidence(self):
        return self.view.passages

    @cached_property
    def loc(self):
        return dict(zip(occurrences(self.answer), range(len(self.answer)), strict=True))

    @cached_property
    def counts(self):
        return Counter(self.answer)

    @cached_property
    def adjacent(self):
        return set(zip(self.answer, self.answer[1:], strict=False))

    @cached_property
    def evidence_counts(self):
        observations = {}
        for i, p in enumerate(self.evidence.parts):
            for x, w in enumerate(p):
                # Include only active paragraphs from this prompt.
                if w not in observations:
                    observations[w] = [i, x, len(p), set()]
                observations[w][-1].add(i)
        return observations

    @cached_property
    def negative(self):
        return any(w in POLAR for w in self.answer)


def groups(order):
    z = np.asarray(order)
    if z.ndim != 2 or len(z) == 0 or not 1 <= z.shape[1] <= STEPS:
        raise ValueError("Invalid response order")
    if any(len(set(v)) != len(v) for v in z):
        raise ValueError("Duplicate response")
    points = []
    for level in range(2, z.shape[1] + 1):
        for path in dict.fromkeys(map(tuple, z[:, :level].tolist())):
            points.append(path)
    return tuple(points)


def stats(question, stop, chain):
    """The routine receives no unavailable replies, even for vocabulary construction."""
    if not 2 <= len(chain) <= STEPS:
        raise ValueError("Invalid number of observations")
    if any(x.msg.question != chain[0].msg.question for x in chain):
        raise ValueError("Question mismatch")
    q = Counter(question)
    views = [tuple(c.loc) for c in chain]
    words = sorted(set().union(*views))
    n = len(words)
    final = chain[-1]
    overall = np.asarray([len(c.answer) for c in chain], float)
    active = np.array([v > 0 for v in overall])
    common = [
        len(chain),
        n,
        len(question),
        len(q),
        len(set(q) - stop),
        int(any(w in POLAR for w in question)),
        overall.max(),
        overall.min(),
        overall.mean(),
        overall.std(),
        int(active.sum()),
        overall[-1],
        len(final.evidence.parts),
        *(int(w in q) for w in ASK),
    ]
    obs = []
    mask = []
    for word, k in words:
        at = (word, k)
        appears = [x.loc.get(at, -1) for x in chain]
        where = [j for j, z in enumerate(appears) if z >= 0]
        if not where:
            raise ValueError("Unseen word")
        present = [z >= 0 for z in appears]
        counts = [x.counts[word] for x in chain]
        cred = [x.evidence.counts[word] for x in chain]
        first, _, len_doc, docs = final.evidence_counts.get(word, (-1, -1, 0, ()))
        feat = [
            *common,
            k,
            len(word),
            word.isdigit(),
            any(c.isdigit() for c in word),
            word in POLAR,
            word in LINK,
            word in stop,
            word in ASK,
            q[word],
            q[word] >= k,
            question.index(word) if q[word] else -1,
            len(where),
            div(len(where), len(chain)),
            div(len(where), sum(active)),
            where[0],
            where[-1],
            where[-1] - where[0] + 1 == len(where),
            where[-1] == len(chain) - 1,
            sum(counts),
            max(counts),
            cred[-1],
            min(cred),
            max(cred),
            first,
            len_doc,
            len(docs),
            div(len(docs), len(final.evidence.parts)),
            sum(u >= k for u in cred),
            sum(v and u >= k for v, u in zip(present, cred, strict=True)),
        ]
        for x, j in zip(chain, appears, strict=True):
            z = x.answer
            amount = x.evidence.counts[word]
            rank, local, total, pp = x.evidence_counts.get(word, (-1, -1, 0, ()))
            previous = (z[j - 1], word) if j >= 1 else None
            following = (word, z[j + 1]) if 0 <= j < len(z) - 1 else None
            both = (previous, following)
            feat.extend(
                (
                    1,
                    len(z),
                    x.msg.abstain,
                    x.msg.generated,
                    x.msg.tokens,
                    len(x.evidence.parts),
                    x.negative,
                    j >= 0,
                    x.counts[word],
                    j,
                    div(j, len(z)) if j >= 0 else -1,
                    len(z) - j - 1 if j >= 0 else -1,
                    j == 0,
                    j >= 0 and j == len(z) - 1,
                    amount,
                    amount >= k,
                    len(pp),
                    rank,
                    div(local, total) if rank >= 0 else -1,
                    sum(t in final.evidence.pairs for t in both),
                    sum(t in x.evidence.pairs for t in both),
                    sum(t in c.adjacent for c in chain for t in both),
                    sum(t in q for t in z[max(0, j - 2) : j + 3]) if j >= 0 else 0,
                )
            )
        feat.extend([0] * (23 * (STEPS - len(chain))))
        obs.append(feat)
        mask.append(present + [False] * (STEPS - len(chain)))
    width = len(common) + 29 + STEPS * 23
    x = np.asarray(obs, dtype="f").reshape(n, width)
    member = np.asarray(mask, bool).reshape(n, STEPS)
    if not np.array_equal(member.sum(0)[: len(chain)], overall):
        raise ArithmeticError("Lost multiplicity")
    choices = []
    for t, c in enumerate(chain):
        local = x[member[:, t]]
        if len(local):
            summary = np.r_[local.mean(0), local.max(0)]
        else:
            summary = np.zeros(width * 2)
        comparisons = []
        for d in chain:
            match = sum(w in d.loc for w in c.loc)
            comparisons.extend(
                [match, div(2 * match, len(c.answer) + len(d.answer)), len(d.answer), d.negative]
            )
        comparisons.extend([0] * 4 * (STEPS - len(chain)))
        choices.append(
            np.concatenate(
                [
                    c.view.features,
                    final.evidence.cover(c.answer),
                    [t, t == len(chain) - 1],
                    common,
                    comparisons,
                    summary,
                ]
            )
        )
    choice = np.asarray(choices, dtype="f")
    if not np.isfinite(choice).all() or not np.isfinite(x).all():
        raise ArithmeticError("Nonfinite input")
    return words, x, member, choice
