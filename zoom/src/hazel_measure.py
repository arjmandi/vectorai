"""Checked records of disjoint conditional branch and literal copy measurements."""

import csv
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .hazel import END, HOME, ROOT, read_file
from .hazel_flow import Extension, edges, laws, make
from .petal import check
from .tulip import digest, save

COUNTS = {"train": 24, "val": 16, "test": 60}
STARTS, CAP = 4, 112
ARRAYS = ("edges", "logp", "nominated", "cuts", "ends", "copies", "shape")


def inputs(part):
    with (ROOT / "results" / f"hazel_{part}_inputs.csv").open() as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == COUNTS[part] and len({a["book"] for a in rows}) == len(rows))
    check(all(a["split"] == part and a["prompts"] == "30" for a in rows))
    return rows


def path(book):
    return HOME / f"{book}-raw.npz"


def indices(values):
    return np.r_[0, np.cumsum(values, dtype="i")]


def openings(t, pieces, z, tree, logp):
    word, _, norm = laws(tree, logp)
    order = np.argsort(-word[:, -1, 1], kind="stable")
    check(len(order) >= STARTS)
    chosen = [Extension.make(t, pieces, z[i], i, CAP) for i in order[:STARTS]]
    return chosen, word, norm


def observations(tree, word, norm, chosen):
    s = word[:, :, 1]
    ix = s.argmax(0)
    mass = np.exp(s)
    unresolved = tree.resolution()[:, -1] > 1
    check(int(ix[-1]) == chosen[0].row)
    return dict(
        words=len(s),
        branches=len(norm) - 1,
        arcs=len(tree.tokens) - 1,
        forced=sum(len(v.ids) for v in chosen),
        missed=sum(v.absent for v in chosen),
        attempts=sum(v.words for v in chosen),
        endpoints=sum(len(v.bounds) for v in chosen),
        terminal=int(sum((v.bounds[:, 2] == END).sum() for v in chosen)),
        root_mass=float(np.exp(norm[0])),
        first=float(mass[:, 0].max()),
        last=float(mass[:, -1].max()),
        moved=int(ix[0] != ix[-1]),
        uncertain=int(unresolved[ix[-1]]),
        unresolved_mass=float(mass[unresolved, -1].sum()),
        margin=float(np.sort(s[:, -1])[-2:] @ [-1, 1]),
    )


@dataclass
class Reply:
    values: dict
    summary: dict

    @classmethod
    def make(cls, ids, tree, logp, word, norm, chosen, ends):
        arcs = edges(tree)
        which = np.array([v.row for v in chosen], "i")
        check(len(np.unique(which)) == len(which) == STARTS)
        cuts = np.concatenate(
            [np.column_stack([np.full(len(v.bounds), v.row, "i"), v.bounds]) for v in chosen]
        )
        lengths = [len(v.ids) for v in chosen]
        copies = np.concatenate([np.asarray(v.ids, dtype="i") for v in chosen])
        check(ends.shape == (len(cuts), 2) and ends.dtype == logp.dtype == np.dtype("f"))
        check(np.isfinite(ends).all() and (ends <= 1e-5).all())
        final = cuts[:, 3] == END
        check(np.array_equal(ends[final, 0], ends[final, 1]))
        check(np.all(np.exp(ends[~final].astype("d")).sum(1) <= 1.0001))
        meta = dict(prefill=len(ids), **observations(tree, word, norm, chosen))
        check(meta["endpoints"] + meta["missed"] == meta["attempts"])
        return cls(
            dict(
                edges=arcs,
                logp=logp,
                nominated=which[None],
                cuts=cuts,
                ends=ends,
                copies=copies,
                shape=np.array([lengths], "i"),
            ),
            meta,
        )


def compress(key, replies):
    check(replies and len(key) == 64)
    bundles = dict(stamp=np.array(key))
    for k in ARRAYS:
        v = [r.values[k] for r in replies]
        bundles[k] = np.concatenate(v, axis=0)
        bundles[k + "_ptr"] = indices([len(q) for q in v])
    return bundles


def unpack(d, key, n):
    check(set(d) == {"stamp", *ARRAYS, *(k + "_ptr" for k in ARRAYS)} and d["stamp"].item() == key)
    out = [{} for _ in range(n)]
    for k in ARRAYS:
        p = d[k + "_ptr"]
        check(p.shape == (n + 1,) and p[0] == 0 and p[-1] == len(d[k]) and (np.diff(p) > 0).all())
        for i, v in enumerate(out):
            v[k] = d[k][p[i] : p[i + 1]]
    return out


def identical(old, new):
    check(set(old) == set(new))
    for k in ARRAYS:
        check(old[k].dtype == new[k].dtype and np.array_equal(old[k], new[k]), "Changed " + k)


def recheck(t, row, old):
    ids, pieces, z, tree = make(row)
    v, w, norm = openings(t, pieces, z, tree, old["logp"])
    new = Reply.make(ids, tree, old["logp"], w, norm, v, old["ends"])
    identical(old, new.values)
    return new


def contents(row, expected=None):
    f = path(row["book"])
    if expected is not None:
        check(digest(f) == expected)
    original = read_file(row["book"], row["sha"])
    check(len(original) == 30)
    with np.load(f, allow_pickle=False) as a:
        old = unpack(dict(a), row["sha"], len(original))
    return original, old


def choose(key):
    return int(sha256(("repeat:" + key).encode()).hexdigest(), 16) % 30


def receipt(row, replies):
    check(len(replies) == 30)
    f = path(row["book"])
    sha = save(f, compress(row["sha"], replies))
    gross = {k: sum(r.summary[k] for r in replies) for k in replies[0].summary}
    for k in ("prefill", "words", "arcs"):
        check(gross[k] == int(row[k]))
    check(gross["branches"] + 30 == int(row["parents"]))
    for k in ("root_mass", "first", "last", "unresolved_mass", "margin"):
        gross[k] = gross[k] / 30
    return dict(
        split=row["split"],
        book=row["book"],
        input=row["sha"],
        raw=sha,
        size=f.stat().st_size,
        repeat=choose(row["sha"]),
        requests=30,
        **gross,
    )
