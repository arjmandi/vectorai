"""Separate a visible question and passage from hidden group and edit metadata."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

from .guten import check
from .hyacinth import roles

ANSWERS = ("yes", "no", "don't know")
PIN = "3c9caa2f2f6960711e7f4d2e800581def2b6c183"
SPLITS = {
    "train": (5832, "f5f8a9d1b64a6c3b111b00d2e125f1d7f4da8b50acfdbc788d2901e2e43d79ec"),
    "dev": (1110, "b9ec9ab7453fbdc61fbed988119c03f507341ac495f1f5f95b13b27f59e639a2"),
    "test": (7240, "ffd7f4ad85689b2317283430a226cd759c3ccc40070e6a32652e7ae84ae90e8e"),
}


@dataclass(frozen=True)
class Input:
    passage: str
    question: str

    def eligible(self):
        return roles(self.question, self.passage) is not None


def visible(r):
    v = Input(r["sentence1"], r["sentence2"])
    check(v.passage.strip() and v.question.strip())
    return v


def signature(rows):
    h = sha256()
    for r in rows:
        for t in (r.passage, r.question):
            x = t.encode("utf-8")
            h.update(len(x).to_bytes(4, "little"))
            h.update(x)
    return h.hexdigest()


def structure(raw):
    groups = defaultdict(dict)
    for i, r in enumerate(raw):
        g = r["PassageID"], r["QuestionID"]
        k = r["PassageEditID"]
        check(k in range(4) and k not in groups[g])
        groups[g][k] = i
    check(all(len({raw[i]["sentence2"] for i in v.values()}) == 1 for v in groups.values()))
    return dict(groups)


def inspect_rows(raw):
    rows = [visible(x) for x in raw]
    groups = structure(raw)
    size = Counter(map(len, groups.values()))
    seen = Counter(k for v in groups.values() for k in v)
    words = [len(x.passage.split()) for x in rows]
    return dict(
        n=len(raw),
        passages=len({t[0] for t in groups}),
        groups=len(groups),
        **{"size" + str(k): size[k] for k in range(1, 5)},
        **{"edit" + str(k): seen[k] for k in range(4)},
        **{"pair" + str(k): sum(0 in v and k in v for v in groups.values()) for k in (1, 2, 3)},
        eligible=sum(r.eligible() for r in rows),
        unique=len(set(rows)),
        words=sum(words),
        longest=max(words),
        **{"fits" + str(k): sum(w <= k for w in words) for k in (48, 112, 224)},
        signature=signature(rows),
    )
