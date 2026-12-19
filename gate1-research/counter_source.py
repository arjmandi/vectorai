"""Candidate date binding edits. All filtering is by source geometry before any model scoring."""

import hashlib
from collections import Counter

import numpy as np
from counter_inventory import SHA256, YEAR, records, unique_year
from qa_data import Source
from relation_data import merge
from surface_fit import ROOT, checked, encode

from common import save_json


def identity(text):
    return hashlib.sha256(text.encode()).hexdigest()


def replace_two(text, a, b):
    if not 0 <= a <= a + 4 <= b <= len(text) - 4 or text[a : a + 4] == text[b : b + 4]:
        raise ValueError("Non-disjoint or unchanged years")
    return text[:a] + text[b : b + 4] + text[a + 4 : b] + text[a : a + 4] + text[b + 4 :]


def geometry(tok, text, qs):
    years = list(YEAR.finditer(text))
    valid = [y for y in years if text.count(y.group()) == 1]
    if len(valid) < 2:
        return "no_competitor"

    def relevant(s, t):
        out = []
        for q in qs:
            target = unique_year(q)
            if target not in (s, t) or {a.strip() for a in q["answers"]} != {target}:
                continue
            if s in q["question"] or t in q["question"]:
                continue
            a = text.index(target)
            if any([a, a + 3] != ij for r in q["detected_answers"] for ij in r["char_spans"]):
                continue
            out.append(q)
        return out

    orig = encode(tok, text)
    if len(orig) > 1380:
        return "above_bound"
    pairs = [(u, v) for i, u in enumerate(valid) for v in valid[i + 1 :]]
    pairs.sort(key=lambda t: (t[1].start() - t[0].start(), t[0].start()))
    found = False
    for u, v in pairs:
        s, t = u.group(), v.group()
        good = relevant(s, t)
        if not good:
            continue
        found = True
        a, b = u.start(), v.start()
        alt = replace_two(text, a, b)
        assert replace_two(alt, a, b) == text
        ids = encode(tok, alt)
        if len(ids) != len(orig) or not np.array_equal(np.sort(ids), np.sort(orig)):
            continue
        diff = np.flatnonzero(ids != orig)
        if len(diff) != 2:
            continue

        def version(source, pieces, swap, good=good, s=s, t=t):
            rows = []
            for q in good:
                name = unique_year(q)
                j = text.index(name)
                label = source[j : j + 4]
                assert label in (s, t) and (name != label) == swap
                rows.append(
                    dict(
                        qid=q["qid"],
                        question=q["question"],
                        answers=[label],
                        detected_answers=[dict(text=label, char_spans=[[j, j + 3]])],
                    )
                )
            return Source(source, pieces, rows, identity(source))

        return (
            version(text, orig, False),
            version(alt, ids, True),
            dict(
                a=a, b=b, indices=diff.tolist(), year_count=len(years), gap=int(diff[1] - diff[0])
            ),
        )
    return "nontransposition" if found else "ineligible_answers"


def paired(tok):
    table = {}
    counts = Counter()
    for r in records():
        text = r["context"]
        for q in r["qas"]:
            counts["qas"] += 1
            if not text.startswith("<P>"):
                counts["not_paragraph"] += 1
                continue
            y = unique_year(q)
            if not y or text.count(y) != 1 or y in q["question"]:
                counts["not_singleton"] += 1
                continue
            uid = identity(text)
            table.setdefault(uid, (text, []))[1].append(q)
    out = []
    for text, qs in table.values():
        r = geometry(tok, text, qs)
        if isinstance(r, str):
            counts[r] += len(qs)
            continue
        counts["retained"] += len(r[0].question_rows)
        counts["other_answer"] += len(qs) - len(r[0].question_rows)
        out.append(r)
    assert 2 * counts["qas"] == sum(counts.values())
    # Both orders induce edges, including any repeated prompt or overlapping sequence.
    docs = [r[k] for r in out for k in (0, 1)]
    merge(docs)
    assert all(a.group == b.group for a, b, _ in out)
    return out, dict(counts)


def main():
    tok = checked()
    pairs, counts = paired(tok)
    sizes = Counter()
    for a, _b, _ in pairs:
        sizes[a.group] += len(a.ids) + 2
    n = [len(a.ids) for a, b, _ in pairs]
    gap = [r["gap"] for _, _, r in pairs]

    def series(v):
        return np.percentile(v, [0, 25, 50, 75, 90, 100]).tolist() if v else []

    info = dict(
        sha=SHA256,
        counts=counts,
        passages=len(pairs),
        groups=len(sizes),
        positions=sum(n),
        length=series(n),
        gap=series(gap),
        largest_group=max(sizes.values(), default=2) - 2,
    )
    print(info, flush=True)
    save_json(ROOT / "counter-source.json", info)


if __name__ == "__main__":
    main()
