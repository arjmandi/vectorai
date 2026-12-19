"""Train role-conditional counts and, separately, an index of exposure to training articles."""

import sys
from time import perf_counter

from src.two_memory import Vocabulary
from src.two_roles import assign
from src.two_titles import collapse

from .common import write
from .two_titles import tasks


def compile_words(release):
    begin = perf_counter()
    vocab = Vocabulary.empty()
    docs = rows = 0
    for q, key in tasks("fit", release=release):
        titles, sentences = collapse(q)
        blocks = dict(zip(titles, sentences, strict=True))
        names = sorted({t for t, _ in key})
        for t, r in zip(names, assign(q.question, names), strict=True):
            if t not in blocks:
                continue
            indices = [j for name, j in key if name == t]
            vocab.update(t, blocks[t], r, indices)
            docs += 1
        rows += 1
        if rows % 20000 == 0:
            print(release, rows, docs, round(perf_counter() - begin, 3), flush=True)
    stats, lookup = vocab.store(release)
    record = dict(
        release=release,
        questions=rows,
        docs=docs,
        articles=len(vocab.entries),
        lines=vocab.counts[:, 0, :].sum(),
        positives=vocab.counts[:, 0, 1].sum(),
        stats=stats,
        lookup=lookup,
        seconds=perf_counter() - begin,
    )
    print(record, flush=True)
    write("twowiki_words_" + release, [record])


if __name__ == "__main__":
    for version in sys.argv[1:]:
        compile_words(version)
