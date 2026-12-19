"""Calibrate one row's sentence odds relative to its competitors and immediate neighbors."""

import numpy as np

from .two_roles import assign

# Columns from the first stage in src/two_sentences.content. They contain no labels.
PARSE = [0, 1, 2, 3, 5, 6, 8, 9, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27]
SHAPE = list(range(28, 57))
NGRAM = [2, 3, 4, 6, 8, 9, 12, 14, 16, 19, 24, 26, 34, 36, 44]
LOCAL = [0, 1, 4, 5, 8, 10, 12, 13]
OBSERVED = 16


def neighbors(values, indices, default=0.0):
    a = values[:, indices]
    before = np.empty_like(a)
    after = np.empty_like(a)
    before[0] = default
    before[1:] = a[:-1]
    after[:-1] = a[1:]
    after[-1] = default
    return np.column_stack((before, after))


def proposals(
    q, names, texts, f, odds, vocabulary, observations=True, roles=None, cardinality=None
):
    if roles is None:
        roles = assign(q, names)
    if cardinality is None:
        cardinality = len(names)
    total = sum(len(doc) for doc in texts)
    if not len(names) or len(f) != total or len(odds) != total:
        raise ValueError("Check conditioning")
    blocks = []
    offset = 0
    for name, lines, role in zip(names, texts, roles, strict=True):
        n = len(lines)
        raw = f[offset : offset + n]
        logits = np.asarray(odds[offset : offset + n], "f")
        offset += n
        top = logits.max()
        runner = -50.0 if n == 1 else np.partition(logits, n - 2)[-2]
        order = np.argsort(-logits, kind="stable")
        rank = np.empty(n, "f")
        rank[order] = np.arange(n)
        ratio = np.exp(logits - top)
        close = vocabulary.terms(lines, role)
        symbols = []
        depth = 0
        for line in lines:
            left = depth
            depth += line.count("(") - line.count(")")
            tokens = line.strip()
            symbols.append(
                [
                    int(tokens.endswith((".", "!", "?"))),
                    int(tokens.startswith(("(", ",", "–", "-", ")"))),
                    int(tokens[:1].islower()),
                    int(tokens[:1].isdigit()),
                    int(tokens.endswith((")", ",", ":", ";"))),
                    int(tokens.count('"') % 2),
                    int(tokens.endswith(("(", "–", "-"))),
                    left,
                    depth,
                ]
            )
        symbols = np.array(symbols, "f")
        fixed = [role, n, cardinality, top, runner, top - runner, (logits > 0).sum()]
        local = np.column_stack(
            (
                logits,
                rank,
                top - logits,
                ratio / ratio.sum(),
                raw[:, [17, 18, 20, 22, 32, 33, 39]],
                symbols,
            )
        )
        blocks.append(
            np.column_stack(
                (
                    local,
                    raw[:, PARSE + SHAPE],
                    np.broadcast_to(np.array(fixed, "f"), (n, len(fixed))),
                    neighbors(local, LOCAL, -15.0),
                    neighbors(symbols, range(symbols.shape[1]), -9.0),
                    close,
                    close[:, NGRAM] - close[:, NGRAM].max(0),
                    neighbors(close, [4, 14, 24, 34, 44]),
                    vocabulary.features(name, lines, role)
                    if observations
                    else np.empty((n, 0), "f"),
                )
            )
        )
    return np.vstack(blocks)


def refine(v, picked, f, odds, vocabulary, observations=True):
    ids = sorted(picked)
    return proposals(
        v.row.question,
        [v.names[i] for i in ids],
        [v.sentences[i] for i in ids],
        f,
        odds,
        vocabulary,
        observations,
    )


def round16(a):
    with np.errstate(over="raise"):
        return a.astype("f2").astype("f")
