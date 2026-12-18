"""Training inputs and model receipts independent of any evaluation target."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE, squad
from .guten import check
from .index import BM, sparse_terms
from .rowan_data import FIT, digest
from .sumac_data import table
from .tamarind import DEPTHS, HOME, POOLS, fingerprint, read_strings
from .tamarind_fit import bank
from .tamarind_residual import GROUPS, features, whitening


def raw(part, side, group):
    check(side in (0, 1) and group in GROUPS and POOLS == ("mean", "idf"))
    x = bank(part, ("query", "doc")[side])[DEPTHS.index(6)]
    return x[1:] if group == "idf" else x


@dataclass
class Source:
    x: np.ndarray
    d: np.ndarray
    tq: np.ndarray
    td: np.ndarray
    lex: object
    y: np.ndarray


def prepare(group):
    inputs = [[raw(p, s, group) for p in FIT] for s in (0, 1)]
    params = whitening(inputs)
    sources = []
    for i, (p, r) in enumerate(zip(FIT, table("tamarind_training"), strict=True)):
        a = squad(p)
        check(p == r["part"] and read_strings(p) == dict(query=a.queries, doc=a.docs))
        check(fingerprint(a.labels) == r["labels"])
        x, d = (features(inputs[s][i], params, s) for s in (0, 1))
        teacher = []
        for side, slot in (("queries", "teacher_q"), ("docs", "teacher_d")):
            f = CACHE / f"{p}-bge-{side}.npy"
            check(digest(f) == r[slot])
            z = np.load(f, mmap_mode="r")
            check(np.allclose(np.linalg.norm(z, axis=1), 1) and z.dtype == np.float32)
            teacher.append(z)
        bm = BM(a.docs)
        v, _, _ = sparse_terms(a.queries, bm.vocab)
        lex = (v @ bm.matrix).tocsr()
        check(lex.dtype == np.float32 and lex.shape == (len(x), len(d)))
        check(np.array_equal(lex[:20].toarray(), bm.score(a.queries[:20])))
        sources.append(Source(x, d, *teacher, lex, a.labels))
    check(sum(len(s.x) for s in sources) == 37273 and sum(len(s.d) for s in sources) == 8248)
    return params, sources


def path(name):
    return HOME / ("residual_" + name + ".npz")


def reopen(row):
    f = path(row["name"])
    check(f.stat().st_size == int(row["bytes"]) and digest(f) == row["sha"])
    with np.load(f) as z:
        a = dict(z)
    check(fingerprint(*(a[k] for k in sorted(a))) == row["values"])
    return a
