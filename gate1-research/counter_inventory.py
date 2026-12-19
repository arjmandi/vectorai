"""Count natural-question year edits before designing the new task. No model predictions."""

import gzip
import hashlib
import json
import re
from collections import Counter

import numpy as np
from surface_fit import ROOT, checked, encode

from common import ZOOM, save_json, verify

SOURCE = ZOOM / "tmp" / "NaturalQuestionsShort.jsonl.gz"
SHA256 = "2ba8b2181b520f81b49d62c0e4a23819f33d5dec0e8cf4a623edcda0feb73530"
YEAR = re.compile(r"(?<!\w)(?:1[0-9]{3}|20[0-2][0-9])(?!\w)")


def records():
    with gzip.open(verify(SOURCE, SHA256), "rt") as f:
        header = json.loads(next(f))["header"]
        assert header == dict(dataset="NaturalQuestionsShort", split="dev")
        for line in f:
            yield json.loads(line)


def unique_year(q):
    possible = {x["text"].strip() for x in q["detected_answers"]}
    if len(possible) != 1:
        return None
    s = next(iter(possible))
    if YEAR.fullmatch(s):
        return s


def main():
    tok = checked()
    totals = Counter()
    bins = Counter()
    counts = Counter()
    sources = {}
    for r in records():
        text = r["context"]
        uid = hashlib.sha256(text.encode()).hexdigest()
        if uid not in sources:
            sources[uid] = len(encode(tok, text))
            years = YEAR.findall(text)
            totals["paragraphs"] += text.startswith("<P>")
            bins[len(set(years))] += 1
        totals["rows"] += 1
        totals["duplicates"] += uid in counts
        counts[uid] += 1
        for q in r["qas"]:
            totals["prompts"] += 1
            query = q["question"]
            label = unique_year(q)
            if label:
                totals["year"] += 1
                totals["year_unique"] += text.count(label) == 1
                totals["year_competing"] += len(set(YEAR.findall(text))) > 1
                if text.count(label) == 1 and label not in query and text.startswith("<P>"):
                    totals["year_unique_paragraph"] += 1
            if re.search(r"\b(not|never|neither|cannot|no)\b", text, re.I):
                totals["negation_in_text"] += 1
    n = list(sources.values())
    result = dict(
        source=SHA256,
        counts=dict(totals),
        unique=len(n),
        positions=int(sum(n)),
        percentiles=np.percentile(n, [0, 10, 25, 50, 75, 90, 95, 99, 100]).tolist(),
        years=dict(bins),
    )
    save_json(ROOT / "counter-inventory.json", result)
    print(result)


if __name__ == "__main__":
    main()
