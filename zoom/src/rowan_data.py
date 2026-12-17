"""The earlier training pairs plus disjoint development pairs for measuring the operator."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .data import CACHE, key, squad
from .rowan import Input, check

FIT = ("fit", "spare", "extra", "stress")
DATA = CACHE / "aperture"
HOME = CACHE / "rowan"


def digest(file):
    h = sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def destination(name):
    check(name in (*FIT, "tune", "pilot"))
    return HOME / (name + ".npz")


@dataclass(frozen=True)
class Stream:
    ids: np.ndarray
    ptr: np.ndarray
    slots: np.ndarray

    @classmethod
    def load(cls, split, kind):
        check(split in (*FIT, "tune", "check") and kind in ("query", "doc"))
        with np.load(DATA / f"{split}_{kind}.npz") as f:
            s = cls(f["ids"].astype("i"), f["ptr"].astype("i8"), f["slots"])
        check(
            s.ptr[0] == 0
            and s.ptr[-1] == len(s.ids)
            and (np.diff(s.ptr) > 0).all()
            and s.slots.shape == (len(s.ids), 2)
        )
        return s

    def tokens(self, i):
        return self.ids[self.ptr[i] : self.ptr[i + 1]]


@dataclass
class Source:
    name: str
    question: Stream
    passage: Stream
    ask: np.ndarray
    addr: np.ndarray
    title: np.ndarray
    lengths: np.ndarray
    ptr: np.ndarray
    prior: np.ndarray | None

    @classmethod
    def make(cls, name):
        check(name in (*FIT, "tune", "pilot"))
        split = "tune" if name == "pilot" else name
        d = squad(split)
        q = Stream.load(split, "query")
        p = Stream.load(split, "doc")
        check(len(d.ids) == len(q.ptr) - 1 and len(d.docs) == len(p.ptr) - 1)
        with np.load(CACHE / f"{split}-rank.npz") as f:
            ids = f["prior"][:, :2]
        order = np.arange(len(d.ids))
        if split == "tune":
            n = 16 if name == "pilot" else 1024
            order = np.array(sorted(order, key=lambda i: key("rowan." + d.ids[i]))[:n])
        truth = d.labels[order]
        rival = ids[order, (ids[order, 0] == truth).astype(int)]
        questions = np.repeat(order, 2)
        docs = np.column_stack((truth, rival)).ravel()
        check((truth != rival).all() and (docs >= 0).all() and (docs < len(d.docs)).all())
        nq = np.diff(q.ptr)[questions]
        nd = np.minimum(np.diff(p.ptr)[docs], 381 - nq)
        check(np.all(nd > 0))
        ptr = np.r_[0, np.cumsum(nd + 1)]
        prior = None
        if split in FIT:
            with np.load(DATA / f"{split}_teacher.npz") as f:
                check(
                    np.array_equal(questions, f["q"])
                    and np.array_equal(docs, f["doc"])
                    and np.array_equal(ptr, f["ptr"])
                )
                prior = f["logit"]
                check(prior.shape == (ptr[-1], 2) and np.isfinite(prior).all())
        return cls(name, q, p, questions, docs, d.cluster[questions], nq + nd + 3, ptr, prior)

    def batch(self, ix):
        pack = Input.make(
            [(self.question.tokens(self.ask[i]), self.passage.tokens(self.addr[i])) for i in ix]
        )
        check(
            np.array_equal(pack.bill, self.lengths[ix])
            and np.array_equal(pack.length + 1, np.diff(self.ptr)[ix])
        )
        return pack

    def order(self, n=24, capacity=1500000):
        """Limit the memory cost of reverse differentiation through softmax."""
        rank = np.argsort(self.lengths, kind="stable")
        j = 0
        while j < len(rank):
            end = min(j + n, len(rank))
            while end > j + 1 and self.lengths[rank[end - 1]] ** 2 * (end - j) > capacity:
                end -= 1
            yield rank[j:end]
            j = end

    def index(self, ix, pack):
        mask = pack.doc | (np.arange(pack.ids.shape[1]) == 0)
        loc = np.nonzero(mask)
        pos = self.ptr[ix[loc[0]]] + np.cumsum(mask, axis=1)[loc] - 1
        check(np.all(pos < self.ptr[ix[loc[0]] + 1]))
        return loc, pos

    def random(self, ix, pack):
        v = np.zeros_like(pack.ids, float)
        for k, r in enumerate(ix):
            v[k, pack.doc[k]] = np.random.default_rng(815722 + int(r)).random(pack.length[k])
        return v
