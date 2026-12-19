"""Immutable reply tables. Public calibration examples and private scoring labels stay separate."""

import hashlib
import sys
from dataclasses import dataclass

import numpy as np
from tokenizers import Tokenizer

from src.audit_order import overlaps
from src.confidence import decisions
from src.data import CACHE, OUT, squad
from src.rank_forecast import observations, opening

from .common import score, write
from .mrqa import data
from .value_read import Calls
from .witness_fetch import DEV, TASKS

ROOT = CACHE / "witness"
SAVE = OUT / "witness"
BASE = ("tune", "check", "test", "adv")
FIELDS = (
    "ids",
    "prior",
    "head",
    "lengths",
    "question",
    "lead",
    "initial",
    "last",
    "starts",
    "ends",
)
PREFIX = "Represent this sentence for searching relevant passages: "


def path(task, part):
    return ROOT / (task + "-" + part + ".npz")


def table(p):
    with np.load(p, allow_pickle=False) as t:
        return dict(t)


def write_npz(p, **fields):
    p.parent.mkdir(exist_ok=True, parents=True)
    t = p.with_suffix(".temporary.npz")
    np.savez(t, **fields)
    t.replace(p)


def tokens(task, d):
    scores = table(CACHE / f"mrqa-{task}.npz")
    earlier = table(CACHE / f"aperture/transfer-{task}-main.npz")
    ids = scores["ids"]
    assert np.array_equal(ids, earlier["ids"])
    ptr = earlier["pointers"]
    lo, hi = ptr[:, :, :2].astype(int).transpose(2, 0, 1)
    t = Tokenizer.from_file(str(CACHE / "bge/tokenizer.json"))
    t.no_padding()
    t.enable_truncation(max_length=384)
    prefix = len(t.encode(PREFIX).ids) - 1
    questions = t.encode_batch([PREFIX + s for s in d.qs])
    first = np.array([v.ids[prefix] for v in questions], "i")
    lengths = np.array([len(v.ids) - 1 - prefix for v in questions], "i")
    del questions
    blocks = t.encode_batch(d.docs)
    words = np.array([len(v.ids) - 2 for v in blocks], "i")
    start, end = earlier["slots"].transpose(2, 0, 1)
    initial = np.zeros_like(ids)
    last = np.zeros_like(ids)
    assert np.all((0 <= lo) & (lo < hi) & (hi <= words[ids]))
    bids = [u.ids for u in blocks]
    offsets = [u.offsets for u in blocks]
    for i, j in np.ndindex(ids.shape):
        k = ids[i, j]
        a, b = 1 + lo[i, j], hi[i, j]
        initial[i, j], last[i, j] = bids[k][a], bids[k][b]
        if start[i, j] != offsets[k][a][0] or end[i, j] != offsets[k][b][1]:
            raise ValueError("Source offsets disagree")
    return dict(
        ids=ids,
        prior=scores["prior"],
        head=ptr,
        lengths=words[ids],
        lead=first,
        question=lengths,
        starts=start,
        ends=end,
        initial=initial,
        last=last,
    ), scores["obs"]


def score8(a, raw):
    return a["prior"] + 1.5 * (raw[..., 2] - 0.5 * raw[..., 3])


def keys(questions):
    return np.argsort(
        np.asarray([hashlib.sha256(s.encode()).digest() for s in questions], dtype="S32"),
        kind="stable",
    )


def normalize(s):
    return " ".join(s.casefold().split())


def metadata(tasks):
    seen = set()
    rows = []
    for task in ("fit", "tune", "check", "spare", "extra", "stress", "test", "adv", *DEV, *tasks):
        if task in TASKS + DEV:
            d = data(task)
            strings = d.qs
            info = dict(
                records=d.records,
                docs=len(d.docs),
                sources=d.contexts,
                unmapped=sum(not a for a in d.targets),
                multi=sum(len(a) > 1 for a in d.targets),
            )
        else:
            d = squad(task)
            strings = d.queries
            info = dict(
                records=len(strings),
                docs=len(d.docs),
                sources=len(set(d.cluster)),
                unmapped=0,
                multi=0,
            )
        q = [normalize(s) for s in strings]
        rows.append(
            dict(
                task=task, n=len(q), unique=len(set(q)), previous=sum(s in seen for s in q), **info
            )
        )
        seen.update(q)
        print(task, rows[-1], flush=True)
        del d
    write("witness_data", rows)


def prepare(task):
    if task not in DEV + BASE:
        raise ValueError("Only development and stress inputs")
    if task in DEV:
        d = data(task)
        a, b = tokens(task, d)
        questions = d.qs
    else:
        previous = Calls(task)
        a, b = previous.a, previous.raw[:, :, 3]
        q = squad(task).queries
        questions = [q[i] for i in a["rows"]]
    write_npz(path(task, "input"), **{k: a[k] for k in FIELDS})
    write_npz(path(task, "paid"), ids=a["ids"], raw=b)
    write_npz(path(task, "keys"), order=keys(questions))
    print(task, len(b), b.shape, float(b[:, :, 6].mean()), flush=True)


@dataclass
class Workload:
    task: str
    a: dict
    raw: np.ndarray
    idx: np.ndarray
    score: np.ndarray
    path: np.ndarray

    @property
    def shape(self):
        return self.score.shape

    @property
    def cost(self):
        return self.raw[:, :, 6].astype("i")

    def labels(self):
        if self.task in BASE:
            c = Calls(self.task)
            places = np.broadcast_to(np.arange(8), self.shape)
            y = c.outcome(places, np.full(self.shape, 4))[self.idx]
            return y, c.cluster[self.idx]
        first = path(self.task, "labels")
        if first.exists():
            f = table(first)
            assert np.array_equal(f["ids"], self.a["ids"])
            return f["y"], f["group"]
        d = data(self.task)
        group = d.group[self.idx]
        y = np.zeros((*self.shape, 4), "d")
        for i, j in np.ndindex(self.shape):
            ix = self.idx[i]
            k = self.a["ids"][i, j]
            b, e = map(int, self.raw[i, j, :2])
            em, f1 = score(d.docs[k][b:e], d.refs[ix])
            hit = float(k in d.targets[ix])
            y[i, j] = [em, f1, hit, hit * f1]
        write_npz(first, ids=self.a["ids"], y=y, group=group)
        return y, group


def read(task, release=False):
    if task not in BASE + DEV and not (release and task in TASKS):
        raise ValueError("Keep the new workloads out of development")
    q = path(task, "keys")
    if not q.exists():
        write_npz(q, order=keys(data(task).qs))
    ix = table(q)["order"]
    a = table(path(task, "input"))
    paid = table(path(task, "paid"))
    assert np.array_equal(a["ids"], paid["ids"])
    a = {k: a[k][ix] for k in FIELDS}
    raw = paid["raw"][ix]
    z = score8(a, raw)
    assert np.array_equal(np.argmax(z, axis=1), decisions(a["prior"], raw)[:, -1])
    assert z.shape == (len(ix), 8) and np.array_equal(np.sort(ix), np.arange(len(ix)))
    row = np.arange(len(ix))
    first = opening(a)
    observations(a, first, raw[row, first[:, 0], :5])
    slope = 2 * a["head"][:, :, 2]
    p = path(task, "union")
    if not p.exists():
        write_npz(p, score=z, slope=slope, sets=overlaps(z, slope))
    s = table(p)
    assert np.array_equal(z, s["score"]) and np.array_equal(slope, s["slope"])
    return Workload(task, a, raw, ix, z, s["sets"])


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        for name in (*DEV, *BASE):
            prepare(name)
            read(name)
    elif sys.argv[1:] == ["metadata"]:
        metadata(TASKS)
    else:
        raise ValueError("Use prepare or metadata")
