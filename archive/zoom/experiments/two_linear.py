"""Fit a conditional text model, separate from the tree-based scorers."""

import sys
from time import perf_counter

import numpy as np

from src.native import extension
from src.two_linear import cues
from src.two_titles import collapse
from src.twowiki import HOME

from .common import write
from .two_titles import tasks


def fit(release):
    begin = perf_counter()
    corpus = extension("two_linear").Corpus()
    n = 0
    for q, key in tasks("fit", release=release):
        names = sorted({t for t, _ in key})
        articles = dict(zip(*collapse(q), strict=True))
        for t, cue in zip(names, cues(q.question, names), strict=True):
            if t not in articles:
                continue
            lines = articles[t]
            corpus.add(lines, *cue, [(t, j) in key for j in range(len(lines))])
        n += 1
        if n % 20000 == 0:
            print(release, n, corpus.size(), round(perf_counter() - begin, 3), flush=True)
    ready = perf_counter()
    weights, losses = corpus.fit(5, 0.145, 945573)
    seconds = perf_counter() - ready
    path = HOME / f"linear-{release}.npz"
    np.savez_compressed(path, weights=weights)
    info = dict(
        release=release,
        questions=n,
        articles=corpus.size()[0],
        features=corpus.size()[1],
        weights=len(weights),
        active=np.count_nonzero(weights),
        bytes=path.stat().st_size,
        gather=ready - begin,
        seconds=seconds,
    )
    print(info, losses, flush=True)
    write(
        f"twowiki_linear_{release}",
        [dict(epoch=i + 1, online_loss=y, **info) for i, y in enumerate(losses)],
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        fit(job)
