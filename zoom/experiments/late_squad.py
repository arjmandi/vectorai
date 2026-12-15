"""ColBERT reranking on the identical 8-passage shortlist. No early truncation of the list."""

import time

import numpy as np

from src.data import CACHE, squad
from src.net import Net, late_vectors

from .candidates import store_file
from .evidence_cache import maxsim


def main(split="test"):
    d = squad(split)
    candidates = np.load(CACHE / f"{split}-rank.npz")["prior"][:, :8]
    model = Net("colbert")
    docs = []
    t = time.perf_counter()
    for i in range(0, len(d.docs), 512):
        docs.extend(late_vectors(model, d.docs[i : i + 512]))
    print("docs", time.perf_counter() - t, flush=True)
    q = np.concatenate(
        [late_vectors(model, d.queries[i : i + 512], True) for i in range(0, len(d.queries), 512)]
    )
    print("questions", time.perf_counter() - t, flush=True)
    qi = np.repeat(np.arange(len(q)), 8)
    p = candidates.ravel()
    ix = np.argsort(p)
    bounds = np.r_[0, np.flatnonzero(np.diff(p[ix])) + 1, len(ix)]
    out = np.empty(len(p), "f")
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        group = ix[a:b]
        pid = p[group[0]]
        out[group] = maxsim([docs[pid]], q[qi[group]])[:, 0]
    np.savez(store_file(split, "colbert"), values=np.column_stack([qi, p, out]).astype("f"))
    print("done", time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    main()
