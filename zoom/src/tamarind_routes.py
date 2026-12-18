"""Produce every student ranking for the current unmarked collection only."""

from itertools import groupby

import numpy as np

from .guten import check
from .index import BM
from .rowan_data import digest
from .sumac_data import table
from .tamarind import HOME, fingerprint, read_strings
from .tamarind_compete import raw, reopen
from .tamarind_rank import assess_positions
from .tamarind_residual import GROUPS, HEADS, NAMES, SCORES, features, key, logits
from .tamarind_search import K, best, normalize_scores


def rank_path(part):
    check(part in ("tune", "check"))
    return HOME / (part + "_residual.npy")


def blocks():
    """The frozen menu begins with two identities, then the two trained collections."""
    for group, records in groupby(HEADS, key=lambda t: t[0]):
        check(group in GROUPS)
        yield group, tuple(records)


def stream(part, batch=384):
    inputs = read_strings(part)
    n, m = len(inputs["query"]), len(inputs["doc"])
    check(K < m < 65536)
    bm = BM(inputs["doc"])
    stamps = {r["name"]: r for r in table("tamarind_residual_models")}
    check(len(stamps) == 14)
    # Regenerate scores only for these queries. No earlier embeddings or rankings.
    left = 0
    for group, work in blocks():
        params = reopen(stamps[group])
        q, d = [features(raw(part, i, group), params, i) for i in (0, 1)]
        check(len(d) == m and len(q) == n)
        heads = []
        names = []
        for g, model, epoch in work:
            check(group == g)
            w = (
                reopen(stamps[model])["epoch" + str(epoch)]
                if epoch
                else np.eye(q.shape[1], dtype="f")
            )
            heads.append(w)
            names.extend(key(g, model, epoch) + "_" + s for s in SCORES)
        check(NAMES[left : left + len(names)] == tuple(names))
        for i in range(0, n, batch):
            asks = inputs["query"][i : i + batch]
            lex = normalize_scores(bm.score(asks))
            results = np.empty((len(names), len(asks), K), "u2")
            for j, w in enumerate(heads):
                for h, x in enumerate(logits(q[i : i + batch], d, w, lex)):
                    results[len(SCORES) * j + h] = best(x)
            yield left, i, results
        left += len(names)
        del heads
    check(left == len(NAMES))


def seal_rank(a, m):
    rows = []
    for name, r in zip(NAMES, a, strict=True):
        assess_positions(r, m)
        rows.append(dict(name=name, n=len(r), m=m, values=fingerprint(r)))
    return rows


def stored(part):
    (r,) = table("tamarind_residual_" + part + "_rank")
    f = rank_path(part)
    check(int(r["bytes"]) == f.stat().st_size and r["sha"] == digest(f))
    a = np.load(f, mmap_mode="r")
    check(a.shape == (len(NAMES), int(r["n"]), K) and a.dtype == np.uint16)
    rows = seal_rank(a, int(r["m"]))
    check(
        [{k: str(v) for k, v in x.items()} for x in rows]
        == table("tamarind_residual_" + part + "_columns")
    )
    return a
