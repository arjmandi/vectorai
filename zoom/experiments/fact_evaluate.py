"""Grade predictions written to a separate file. Benchmark references and aliases stop here."""

import sys
import zipfile
from collections import Counter, defaultdict
from time import perf_counter

import orjson

from src.fact_metrics import Rubric
from src.two_scoring import grades, surface
from src.two_sentences import metric
from src.twowiki import HOME, rows, separated

from .common import write
from .fact_invariants import eligible_ids
from .fact_roster import stream
from .two_titles import december, selected


def grading(name):
    release, use = name.split("_")
    if release not in ("apr", "dec") or use not in ("dev", "probe", "control", "stack"):
        raise ValueError(name)
    iterator, file, path = (
        (rows, "april7.zip", "id_aliases.json")
        if release == "apr"
        else (december, "dec.zip", "data_ids/id_aliases.json")
    )
    with zipfile.ZipFile(HOME / file) as z, z.open(path) as f:
        aliases = {}
        for line in f:
            part = orjson.loads(line)
            aliases[part["Q_id"]] = set(part["aliases"] + part["demonyms"])
    for row in iterator("dev" if use == "dev" else "train"):
        q, key = separated(row)
        if selected(q, use):
            yield row, q, key, Rubric.load(eligible_ids(row, use), aliases)


def scores(row, q, key, guide, metrics):
    table = surface(q)
    result = {}
    words = {}
    lines = {}
    links = {}
    address = {}
    for method, rec in metrics.items():
        text, quotes, titles, triples, operation, pay = rec
        picked = frozenset(map(tuple, titles))
        if picked not in lines:
            lines[picked] = grades(table, picked, key)
        if text not in words:
            words[text] = guide.words(text)
        program = tuple(map(tuple, triples))
        if program not in links:
            links[program] = guide.triples(program)
        strict, word = words[text]
        ev, one = links[program]
        support = lines[picked]
        prec = word[2] * support["p"] * ev[2]
        recall = word[3] * support["r"] * ev[3]
        joint = 2 * prec * recall / (prec + recall) if prec + recall else 0.0
        spans = tuple(map(tuple, quotes))
        if spans not in address:
            for t, j, a, b, v in spans:
                if not (
                    t in table
                    and 0 <= j < len(table[t])
                    and 0 <= a < b <= len(table[t][j])
                    and table[t][j][a:b] == v
                ):
                    raise ValueError("Invalid citation")
            loc = {(t, j) for t, j, a, b, v in spans}
            e, f, _, _ = metric(loc, key)
            address[spans] = (e, f, loc)
        e, f, loc = address[spans]
        result[method] = dict(
            question=1,
            parsed=int(operation != "unknown"),
            em=word[0],
            f1=word[1],
            prec=word[2],
            recall=word[3],
            literal_em=strict[0],
            literal_f1=strict[1],
            title=support["title"],
            sp_em=support["em"],
            sp_f1=support["f1"],
            sp_prec=support["p"],
            sp_recall=support["r"],
            evi_em=ev[0],
            evi_f1=ev[1],
            evi_prec=ev[2],
            evi_recall=ev[3],
            distinct_em=one[0],
            distinct_f1=one[1],
            joint_em=word[0] * support["em"] * ev[0],
            joint_f1=joint,
            joint_prec=prec,
            joint_recall=recall,
            quotes=len(spans),
            words=support["words"],
            quote_em=e,
            quote_f1=f,
            nested=int(loc <= picked and {t for t, j in loc} == {t for t, j in picked}),
            literal=int(any(v == text for t, j, a, b, v in spans)),
            output=int(bool(text)),
            **pay,
        )
    return result


def summarize(name, label):
    start = perf_counter()
    totals = defaultdict(Counter)
    count = 0
    for (row, q, key, guide), (h, values) in zip(grading(name), stream(name, label), strict=True):
        if q.qid != h:
            raise ValueError("Article order changed")
        subset = scores(row, q, key, guide, values)
        count += 1
        for method, r in subset.items():
            for kind in ("all", row["type"]):
                totals[method, kind].update(r)
        if count % 2500 == 0:
            print(label, count, round(perf_counter() - start, 3), flush=True)
    records = []
    for (method, kind), v in totals.items():
        n = v["question"]
        records.append(
            dict(
                name=name,
                method=method,
                group=kind,
                n=n,
                **{k: x / n for k, x in v.items() if k != "question"},
            )
        )
        if kind == "all":
            print(
                name,
                method,
                n,
                *[
                    round(100 * v[k] / n, 3)
                    for k in ("title", "sp_em", "sp_f1", "em", "f1", "evi_em", "joint_em", "nested")
                ],
                flush=True,
            )
    write(f"fact_{name}_{label}", records)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        summarize(job, sys.argv[1])
