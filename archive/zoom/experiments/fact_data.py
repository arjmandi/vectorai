"""Create training labels through literal answer alignment. Question data never become writer inputs."""

import sys
from collections import Counter, defaultdict
from io import BufferedReader
from time import perf_counter

import orjson
import zstandard as zstd

from src.fact_labels import mask_question, match_triples
from src.two_roles import source_key
from src.two_scoring import surface
from src.twowiki import HOME, separated

from .common import write
from .two_titles import december, selected

WORK = HOME / "facts"


def article_records(split):
    with BufferedReader(zstd.open(WORK / f"{split}.jsonl.zst", "rb")) as f:
        for line in f:
            yield orjson.loads(line)


def open_gather(split):
    if split not in ("fit", "stack", "probe", "control"):
        raise ValueError(split)
    begin = perf_counter()
    totals = Counter(questions=0, edges=0, unseen=0, tied=0, unnamed=0, excess=0, unknown=0)
    records = {}
    patterns = defaultdict(Counter)
    for item in december("train"):
        q, key = separated(item)
        if not selected(q, split):
            continue
        table = surface(q)
        names = sorted({t for t, j in key})
        expression, roots = mask_question(q.question, names)
        values, miss, ties = match_triples(table, key, item["evidences"])
        addressed = {(t, j) for (t, r), spans in values.items() for j, _, _ in spans}
        totals.update(
            questions=1,
            edges=len(item["evidences"]),
            unseen=miss,
            tied=ties,
            unnamed=len(key - addressed),
            excess=len(addressed - key),
            unknown=sum(int(t not in table) for t in names),
        )
        first = set()
        second = set()
        for (t, r), spans in values.items():
            lines = table[t]
            h = source_key(t, lines)
            if h not in records:
                records[h] = (t, lines, defaultdict(Counter))
            if records[h][:2] != (t, lines):
                raise ValueError("Source collision")
            records[h][2][r][spans] += 1
            (first if t in roots else second).add(r)
        if (
            len(first) == 1
            and len(second) <= 1
            and (len(names) == len(roots)) == (len(second) == 0)
        ):
            patterns[expression][(len(names), next(iter(first)), next(iter(second), ""))] += 1
        if totals["questions"] % 25000 == 0:
            print(
                split,
                totals["questions"],
                len(records),
                round(perf_counter() - begin, 3),
                flush=True,
            )

    if totals["excess"]:
        raise ArithmeticError("Unlabeled sentence")
    info = defaultdict(Counter)
    WORK.mkdir(exist_ok=True, parents=True)
    total_sentences = words = 0
    with zstd.open(WORK / f"{split}.jsonl.zst", "wb") as target:
        for h, (t, lines, data) in sorted(records.items()):
            total_sentences += len(lines)
            words += sum(len(s.split()) for s in lines)
            fields = {}
            for r, ctr in sorted(data.items()):
                fields[r] = sorted(ctr.items(), key=lambda x: (-x[1], x[0]))
                spans = {x for group in ctr for x in group}
                lines_seen = {j for j, _, _ in spans}
                info[r].update(
                    articles=1,
                    readings=ctr.total(),
                    distinct=len(ctr),
                    conflicts=int(len(ctr) > 1),
                    occurrences=len(spans),
                    multiple=int(len(lines_seen) > 1),
                    nonfirst=int(0 not in lines_seen),
                )
            target.write(orjson.dumps((h, t, lines, fields)) + b"\n")
    rules = {h: sorted(u.items(), key=lambda x: (-x[1], x[0])) for h, u in sorted(patterns.items())}
    (WORK / f"{split}-patterns.json").write_bytes(orjson.dumps(rules))
    seen = sum(r.total() for r in patterns.values())
    counts = dict(
        split=split,
        **totals,
        sources=len(records),
        sentences=total_sentences,
        words=words,
        templates=len(rules),
        assigned=seen,
        majority=sum(e[0][1] for e in rules.values()),
        seconds=perf_counter() - begin,
    )
    write(f"fact_{split}_training", [counts])
    write(f"fact_{split}_relations", [dict(channel=k, **d) for k, d in sorted(info.items())])
    print(counts, flush=True)


if __name__ == "__main__":
    for field in sys.argv[1:]:
        open_gather(field)
