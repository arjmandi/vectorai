"""Corpus-only inventory of active and passive event phrases in SearchQA dev contexts."""

import gzip
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter as clock

from surface_fit import ROOT

from common import ZOOM, save_json, verify

SHA = "c84d2cc02cac5aa9d576ce1cd22900e9d75fe8a37bc795901c36cae6ef9e5ff0"
SOURCE = ZOOM / "tmp/SearchQA.jsonl.gz"
VERBS = tuple(
    """defeated beat replaced succeeded married helped killed hired fired appointed led trained taught played portrayed directed founded discovered designed painted wrote composed owned acquired bought launched produced invented built ruled nominated supported captured conquered met invited interviewed introduced called created visited joined selected named arrested assassinated reached signed coached managed""".split()
)
LINK = {
    "beat": "beaten",
    "wrote": "written",
    "led": "led",
    "taught": "taught",
    "met": "met",
    "built": "built",
    "bought": "bought",
}
ARTICLES = set(
    """The This Their It They His Her Its Is Which A An Who Us You More In Of On When Was Where Over As No He She Just If To At And After With From All For By Before About But First I Be New Another That Two One During Most As Such Than JohnDoe Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec January February March April June July August September October November December How What Why""".split()
)
WORD = r"[A-Z][a-z]{2,20}"
SLOT = WORD + r"(?: " + WORD + r"){0,2}"
KEYS = {v: (v, False) for v in VERBS}
KEYS.update({"was " + LINK.get(v, v) + " by": (v, True) for v in VERBS})
CHECK = re.compile(
    r"\b(?P<head>" + SLOT + r") (?P<verb>" + "|".join(KEYS) + r") (?P<tail>" + SLOT + r")\b"
)


def reader():
    with gzip.open(verify(SOURCE, SHA), "rt") as f:
        h = json.loads(next(f))["header"]
        if h["dataset"] != "SearchQA" or h["split"] != "dev":
            raise ValueError("Wrong source")
        for r in f:
            yield json.loads(r)


def mentions(text):
    for item in CHECK.finditer(text):
        left, right = item["head"], item["tail"]
        if set((left + " " + right).split()).intersection(ARTICLES) or left == right:
            continue
        v, passive = KEYS[item["verb"]]
        a, b = ("tail", "head") if passive else ("head", "tail")
        yield dict(
            verb=v,
            passive=passive,
            sender=item[a],
            recipient=item[b],
            active_span=item.span(a),
            passive_span=item.span(b),
            where=item.span(),
        )


def main():
    start = clock()
    n = 0
    docs = Counter()
    voices = Counter()
    counts = Counter()
    hits = defaultdict(set)
    unique = set()
    pairs = Counter()
    for rec in reader():
        n += 1
        context = rec["context"]
        digest = sha256(context.encode()).hexdigest()
        if digest in unique:
            continue
        unique.add(digest)
        rows = list(mentions(context))
        for r in rows:
            v = r["verb"]
            docs[v] += 1
            hits[v].add(digest)
            voices["passive" if r["passive"] else "active"] += 1
        counts["with_phrase"] += int(bool(rows))
        counts["distinct_events"] += int(
            len({(r["sender"], r["recipient"], r["verb"]) for r in rows}) >= 2
        )
        for a in rows:
            for b in rows:
                if a["recipient"] == b["sender"] and a["sender"] != b["recipient"]:
                    pairs[f"{a['verb']} {b['verb']}"] += 1
    if n != 16980:
        raise ValueError("Release count changed")
    result = dict(
        source=SHA,
        records=n,
        contexts=len(unique),
        counts=counts,
        forms=voices,
        mentions=docs,
        by_verb={v: len(groups) for v, groups in hits.items()},
        compositions=pairs,
        elapsed_s=clock() - start,
    )
    save_json(ROOT / "actor-inventory.json", result)
    print(n, counts, voices, docs.most_common(12), sum(pairs.values()), flush=True)


if __name__ == "__main__":
    main()
