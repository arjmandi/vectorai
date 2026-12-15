"""Evaluation only. No function in this module is used to choose supporting facts."""

import hashlib
from collections import Counter

import orjson

from .two_roles import assign, source_key
from .two_sentences import metric
from .two_titles import collapse


def digest(support):
    payload = orjson.dumps(sorted(support))
    return hashlib.sha256(payload).hexdigest()


def surface(problem):
    return dict(zip(*collapse(problem), strict=True))


def independent(support, key):
    # Literal set check plus an explicit compatibility branch for a normalization collision.
    got = Counter((t.lower(), j) for t, j in frozenset(support))
    want = Counter((t.lower(), j) for t, j in frozenset(key))
    a, b = got.keys(), want.keys()
    exact = int(a == b)
    if len(a) == got.total() and len(b) == want.total():
        return exact, 2 * len(a & b) / (len(a) + len(b)) if a or b else 0.0
    all_p = sum(got[e] for e in a & b)
    missing = sum(want[e] for e in b - a)
    den = all_p + got.total() + missing
    return exact, 2 * all_p / den if den else 0.0


def grades(data, answer, key):
    if not answer or not key or not all(t in data and 0 <= j < len(data[t]) for t, j in answer):
        raise ValueError("Check predicted address")
    em, f1, precision, recall = metric(answer, key)
    if (em, f1) != independent(answer, key):
        raise ValueError("Disagreement in address scoring")
    got, ref = {t for t, _ in answer}, {t for t, _ in key}
    return dict(
        em=em,
        f1=f1,
        p=precision,
        r=recall,
        title=int(got == ref),
        title_f1=2 * len(got & ref) / (len(got) + len(ref)),
        count=len(answer),
        words=sum(len(data[t][j].split()) for t, j in answer),
    )


def facts(q, data, key, saved):
    need = {(t.lower(), j) for t, j in key}
    available = {(t, j) for t in data for j in range(len(data[t]))}
    all_names = {(t.lower(), j) for t, j in available}
    bound, f1, _, _ = metric({x for x in available if (x[0].lower(), x[1]) in need}, key)
    titles = sorted({t for t, _ in key})
    seen = [source_key(t, data.get(t, ())) for t in titles]
    roles = assign(q.question, titles)
    history = sum(str(r) in saved.get(h, {}) for r, h in zip(roles, seen, strict=True))
    return dict(
        four=int(len(titles) == 4),
        missing=len(key - available),
        feasible=bound,
        ceiling=f1,
        addresses=len(key),
        title_n=len(titles),
        docs=len(data),
        original_n=len(q.titles),
        duplicate=len(q.titles) - len(data),
        case_collision=int(len(all_names) < len(available) or len(need) < len(key)),
        any_article=int(any(k in saved for k in seen)),
        history=history,
        first=int(all(j == 0 for t, j in key)),
    )


def components(labels):
    """Use shared reference titles to connect questions, after inference."""
    parents = list(range(len(labels)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, key in enumerate(labels):
        for t, _ in sorted(key):
            j = seen.setdefault(t.lower(), i)
            a, b = find(i), find(j)
            parents[max(a, b)] = min(a, b)
    return [find(i) for i in range(len(labels))]
