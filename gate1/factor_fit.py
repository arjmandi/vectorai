"""Discover categorical structure from observed embeddings before constructing the field."""

from itertools import combinations

import factor_code as fc
import numpy as np
import spectral as law
from machine import attributes, words


def onehot(a):
    x = a.ravel()
    return np.eye(int(x.max()) + 1)[x]


def depends(y, x):
    """Whether a partition is a deterministic function of another on this input."""
    a = np.bincount(x * (int(y.max()) + 1) + y, minlength=(int(x.max()) + 1) * (int(y.max()) + 1))
    return bool((np.count_nonzero(a.reshape(int(x.max()) + 1, -1), axis=1) <= 1).all())


def conditional(y, x):
    """Code each child's class by local frequency rank inside its parent."""
    k = int(y.max()) + 1
    counts = np.bincount(x * k + y, minlength=(int(x.max()) + 1) * k).reshape(-1, k)
    rank = np.argsort(np.argsort(-counts, axis=1, kind="stable"), axis=1)
    return fc.canonical(rank[x, y])


def useful(a, groups):
    if any(depends(a, x) for x in groups):
        return False
    return not any(depends(a, x * (int(y.max()) + 1) + y) for x, y in combinations(groups, 2))


def recurring(fields):
    """Repeated features across distinct offsets. Does not persist their values."""
    table = fields.reshape(-1, law.M, fields.shape[1])
    hits = {}
    for j in range(law.M):
        for col in table[:, j].T:
            ids = fc.canonical(col)
            if 1 <= ids.max() < fc.MAX_CLASSES:
                hits.setdefault(tuple(ids.tolist()), set()).add(j)
    ranked = sorted(hits, key=lambda a: (-len(hits[a]), -max(a)))
    groups = []
    for p in ranked:
        if len(hits[p]) < 2:
            continue
        x = np.asarray(p)
        if not useful(x, groups):
            continue
        choices = [x] + [conditional(x, prior) for prior in groups]
        best = min(choices, key=lambda a: int(a.max()))
        if best.max() and useful(best, groups):
            groups.append(best)
        if len(groups) >= fc.FACTORS - 1:
            break
    return groups


def styles(fields, tokens, groups):
    """Find recurring lexical variation after conditioning on predicted typed attributes."""
    n = fields.shape[0] // law.M
    changes = []
    offsets = 0
    by_slot = tokens.reshape(n, law.M, -1)
    facts = fields.reshape(n, law.M, -1)
    for j in range(law.M):
        columns = by_slot[:, j]
        types = fc.canonical(facts[:, j])
        used = False
        for word in np.unique(columns):
            if word == 0:
                continue
            count = (columns == word).sum(axis=1)
            if not np.all(count == count[0]) and not depends(count, types):
                changes.append(count)
                used = True
        offsets += int(used)
    if offsets >= 2:
        labels = fc.canonical(np.column_stack(changes))
        if 1 <= labels.max() < fc.MAX_CLASSES and useful(labels, groups):
            return [labels]
    return []


def layouts(fields, tokens):
    n = len(fields) // law.M
    groups = recurring(fields)
    if not groups:
        yield "constant", fc.Grid(np.empty((n, 0), int))
        return
    yield "roles", fc.Grid(np.column_stack(groups))
    lexical = styles(fields, tokens, groups)
    if lexical:
        yield "roles_words", fc.Grid(np.column_stack(groups + lexical))


def signals(y, fields, tokens):
    out = {"states": y}
    out["facts"] = np.column_stack([onehot(col + 1) for col in fields.T])
    out["polarity"] = (fields[:, 0:1] == 1).astype(float)
    out["words"] = np.column_stack([onehot(col) for col in tokens.T])
    return out


def spectrum(grid, planes):
    scores = {}
    for name, y in planes.items():
        a = grid.analyze(y)
        scores[name] = np.sum(a * a, axis=1) / max(float(np.sum(y * y)), 1e-12)
    return scores


def rank(grid, scores, budget, bits, policy):
    score = sum(v * scores[k] for k, v in policy.items())
    size = grid.capacity(budget, bits)
    if size <= 0:
        raise ValueError("No complete mode")
    return np.sort(np.argsort(-score, kind="stable")[:size])


def diagnostics(y, head, word):
    f, _ = attributes.infer(y, head)
    t = words.predict(y, word)
    return f, t, signals(y, f, t)
