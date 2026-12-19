"""Source-only census of paired polarity clauses in the unused TriviaQA-web release."""

import gzip
import hashlib
import itertools
import json
import re
from collections import Counter

from surface_fit import ROOT

from common import ZOOM, save_json, verify

SHA = "faf8add436de5a5fa81071a4e7190850d7e9a20acc811439e8a127ba8ec25640"
SOURCE = ZOOM / "tmp/TriviaQA-web.jsonl.gz"
AUXILIARY = (
    "is",
    "was",
    "are",
    "were",
    "has",
    "had",
    "have",
    "can",
    "could",
    "would",
    "will",
    "should",
    "may",
    "might",
    "does",
    "did",
    "do",
)
POSITIVE = (
    "also",
    "still",
    "then",
    "already",
    "once",
    "again",
    "often",
    "always",
    "later",
    "only",
    "first",
    "originally",
    "actually",
    "just",
    "even",
)
NEGATIVE = ("not", "never")
EXCEPTIONS = (
    "only",
    "necessarily",
    "just",
    "until",
    "without",
    "because",
    "always",
    "quite",
    "as",
    "even",
    "any",
    "yet",
    "often",
    "ever",
    "so",
    "much",
    "enough",
    "all",
    "to",
    "known",
    "uncommon",
    "really",
    "possible",
    "easy",
    "clear",
)
PAIR = re.compile(
    r"\b(?P<subject>[A-Za-z][A-Za-z'-]{1,22}) (?P<aux>"
    + "|".join(AUXILIARY)
    + r") (?P<adv>"
    + "|".join((*POSITIVE, *NEGATIVE))
    + r") (?P<next>[A-Za-z][A-Za-z'-]{1,26})\b"
)


def records():
    with gzip.open(verify(SOURCE, SHA), "rt") as f:
        assert json.loads(next(f))["header"] == dict(dataset="TriviaQA-web", split="dev")
        for line in f:
            yield json.loads(line)


def sites(text):
    return [s for s in PAIR.finditer(text) if s["next"].lower() not in EXCEPTIONS]


def choices(sites):
    neg = [s for s in sites if s["adv"] in NEGATIVE]
    pos = [s for s in sites if s["adv"] in POSITIVE]
    return itertools.product(neg, pos)


def main():
    seen = set()
    counts = Counter()
    shape = Counter()
    adv = Counter()
    examples = []
    for row in records():
        text = row["context"]
        counts["rows"] += 1
        counts["questions"] += len(row["qas"])
        h = hashlib.sha256(text.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        counts["unique"] += 1
        matched = sites(text)
        if any(s["adv"] in NEGATIVE for s in matched):
            counts["negative"] += 1
        tests = set()
        for a, b in choices(matched):
            tests.add("any")
            span = abs(a.start() - b.start())
            if not 64 <= span <= 1600 or a["next"].lower() == b["next"].lower():
                continue
            tests.add("near")
            shape[a["aux"], b["aux"]] += 1
            adv[a["adv"], b["adv"]] += 1
            if a["aux"] == b["aux"]:
                tests.add("same_aux")
                if a["subject"].lower() == b["subject"].lower():
                    tests.add("same_subject")
                if a["subject"][0].isupper() and b["subject"][0].isupper():
                    tests.add("capitalized")
                if b["adv"] == "also":
                    tests.add("also")
            if (
                a["subject"][0].isupper()
                and b["subject"][0].isupper()
                and a["subject"].lower() != b["subject"].lower()
            ):
                tests.add("two_capitals")
            if (
                a["subject"].lower() != b["subject"].lower()
                and a["next"].lower() != b["next"].lower()
            ):
                tests.add("different")
                if len(examples) < 10:
                    examples.append(dict(a=a[0], b=b[0], gap=span))
        counts.update(tests)

    def profile(c):
        return [dict(left=t[0], right=t[1], n=k) for t, k in c.most_common()]

    x = dict(
        input_sha=SHA,
        counts=dict(counts),
        combinations=profile(shape),
        adverbs=profile(adv),
        examples=examples,
    )
    save_json(ROOT / "scope-inventory.json", x)
    print(dict(counts), examples, flush=True)


if __name__ == "__main__":
    main()
