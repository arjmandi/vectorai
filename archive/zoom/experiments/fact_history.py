"""Use only training examples to derive alias, linked title, and exact quotation tables."""

from collections import Counter, defaultdict
from time import perf_counter

import orjson
import zstandard as zstd

from src.fact_history import coordinates, described
from src.fact_labels import mask_question, match_triples
from src.two_coordinates import Surface
from src.two_scoring import surface
from src.twowiki import separated

from .common import write
from .fact_data import WORK, article_records
from .two_titles import december, selected

REGISTRY = WORK / "aligned.zst"


def quotations():
    data = defaultdict(dict)
    vocab = defaultdict(Counter)
    count = 0
    for _, title, lines, fields in article_records("fit"):
        sub = Surface.from_lines(lines)
        table = data[title].setdefault(sub.compact, {})
        for r, labels in fields.items():
            ctr = Counter({tuple(tuple(x) for x in h): n for h, n in table.get(r, [])})
            for spans, n in labels:
                iv = tuple(coordinates(sub, j, a, b, lines[j]) for j, a, b in spans)
                ctr[iv] += n
                for text in {lines[j][a:b].strip().lower() for j, a, b in spans}:
                    vocab[r][text] += 1
            table[r] = sorted(ctr.items(), key=lambda x: (-x[1], x[0]))
            count += 1
    return data, count, vocab


def links():
    names = defaultdict(Counter)
    pairs = defaultdict(lambda: defaultdict(Counter))
    counts = Counter(examples=0, ambiguous=0, missing=0, links=0)
    for x in december("train"):
        q, key = separated(x)
        if not selected(q, "fit"):
            continue
        selected_titles = {t for t, j in key}
        _, roots = mask_question(q.question, selected_titles)
        targets = sorted(selected_titles - set(roots))
        if not len(targets) == len(roots) or not 1 <= len(targets) <= 2:
            continue
        table = surface(q)
        edges, _, _ = match_triples(table, key, x["evidences"])
        known = []
        counts.update(examples=1)
        for t in roots:
            aliases = [
                (r, {table[t][j][a:b] for j, a, b in group})
                for (u, r), group in edges.items()
                if u == t
            ]
            if len(aliases) != 1 or len(aliases[0][1]) != 1:
                break
            known.append((t, aliases[0][0], next(iter(aliases[0][1]))))
        if len(known) != len(targets):
            counts.update(missing=1)
            continue
        if len(known) == 2:

            def weight(order, table=table, known=known):
                return sum(
                    described(h, n, table[n]) for (_, _, h), n in zip(known, order, strict=True)
                )

            s = weight(targets) - weight(targets[::-1])
            if s == 0:
                counts.update(ambiguous=1)
                continue
            if s < 0:
                targets.reverse()
        for (u, r, text), t in zip(known, targets, strict=True):
            names[t][text] += 1
            pairs[u][r][t] += 1
            counts.update(links=1)

    def ranked(ctr):
        return sorted(ctr.items(), key=lambda x: (-x[1], x[0]))

    return (
        {t: ranked(v) for t, v in names.items()},
        {u: {r: ranked(t) for r, t in rows.items()} for u, rows in pairs.items()},
        counts,
    )


def save(path, data):
    with zstd.open(path, "wb") as target:
        target.write(orjson.dumps(data, option=orjson.OPT_SORT_KEYS))


def build():
    start = perf_counter()
    aliases, pairs, counts = links()
    print("assembled", counts, flush=True)
    vocab_path = WORK / "phrases.zst"
    answers, n, vocab = quotations()
    save(vocab_path, vocab)
    save(REGISTRY, dict(answers=answers, aliases=aliases, pairs=pairs))
    result = dict(
        names=len(aliases),
        titles=len(answers),
        relations=n,
        table=REGISTRY.stat().st_size,
        vocabulary=vocab_path.stat().st_size,
        seconds=perf_counter() - start,
        **counts,
    )
    print(result, flush=True)
    write("fact_registry", [result])


if __name__ == "__main__":
    build()
