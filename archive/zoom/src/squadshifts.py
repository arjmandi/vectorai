"""Build deduplicated open-collection evaluations from the SQuADShifts 1.0 release."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import orjson

from .beacon import require
from .data import CACHE, Panel, key

HOME = CACHE / "squadshifts"
BASE_URL = "https://raw.githubusercontent.com/modestyachts/squadshifts-website/master/datasets/"
SOURCES = {
    "new_wiki": "1d50a0ca4cdab88d038b52ea8a2d0510af6038d7f41a0a256b9659237769d0ee",
    "nyt": "fd55ae252cc735a695fab4473d4cd605b154183ac3b3eb63068f53cfc86f36d6",
    "reddit": "b4ac346dbf1816fdec80fdcf91d06a4b754fa51e47960fa8614a94f37ea42a4b",
    "amazon_reviews": "9db7bdee84a91f0fb80b9e74f365042fbbb217cb8e0a7e73bb071245472589b6",
}
COUNTS = dict(
    new_wiki=(7730, 1581), nyt=(9777, 2017), reddit=(9574, 2033), amazon_reviews=(9338, 2050)
)
PANELS = tuple(SOURCES)
MIX = "combined"
SECTIONS = {k: (k,) for k in PANELS} | {MIX: PANELS}


def normalize(q):
    return " ".join(q.casefold().split())


def origin(name):
    require(name in SOURCES, "No such collection")
    return HOME / (name + "_v1.0.json")


def verified(name):
    data = origin(name).read_bytes()
    require(sha256(data).hexdigest() == SOURCES[name], "SQuADShifts version changed")
    return orjson.loads(data)["data"]


def checksum(rows):
    return sha256(orjson.dumps(rows)).hexdigest()


@dataclass(frozen=True)
class Request:
    pages: list
    questions: list

    def audit(self):
        return dict(
            n=len(self.questions),
            documents=len(self.pages),
            page_sha=checksum(self.pages),
            question_sha=checksum(self.questions),
        )


def prepare(entries, previous, known, by_text):
    pages, where, titles = [], {}, []
    requests = []
    duplicates = 0
    for g, article in enumerate(entries):
        for p in article["paragraphs"]:
            text = p["context"]
            require(bool(normalize(text)) and normalize(text) not in known, "Prior or empty source")
            j = where.setdefault(text, len(pages))
            if j == len(pages):
                pages.append(text)
                titles.append(article["title"])
            else:
                duplicates += 1
            for q in p["qas"]:
                name = q["id"]
                requests.append((key("squadshifts:" + name), name, j, j if by_text else g, q))
    require(len({t[1] for t in requests}) == len(requests) > 0, "Repeated question ID")
    ids, clusters, labels, qs, refs = [], [], [], [], []
    unique = set()
    overlap = 0
    matches = 0
    cases = Counter(normalize(t[4]["question"]) for t in requests)
    require("" not in cases, "Empty question")
    for _, name, j, group, q in sorted(requests):
        clean = q["question"].strip()
        tag = normalize(clean)
        answers = q["answers"]
        text = pages[j]
        require(
            answers
            and any(
                t["text"]
                and t["answer_start"] >= 0
                and text[t["answer_start"] : t["answer_start"] + len(t["text"])] == t["text"]
                for t in answers
            ),
            "Missing reference",
        )
        if tag in unique:
            continue
        unique.add(tag)
        if tag in previous:
            overlap += 1
            continue
        ids.append(name)
        clusters.append(group)
        labels.append(j)
        qs.append(clean)
        refs.append([a["text"] for a in answers])
        matches += cases[tag] > 1
    require(len(qs) == len(unique) - overlap > 0, "No independent questions")
    known.update(normalize(p) for p in pages)
    previous.update(unique)
    panel = Panel(pages, qs, ids, np.array(clusters), np.array(labels), refs, titles)
    summary = dict(
        **Request(pages, qs).audit(),
        total=len(requests),
        distinct=len(unique),
        prior=overlap,
        repeated=len(requests) - len(unique),
        ambiguous_strings=matches,
        repeated_sources=duplicates,
        groups=len(set(clusters)),
        unit="paragraph" if by_text else "article",
        identity=checksum([ids, clusters, labels, refs]),
    )
    return panel, summary


def mask(name, panel):
    require(
        name in COUNTS
        and (len(panel.queries), len(panel.docs)) == COUNTS[name]
        and len({normalize(q) for q in panel.queries}) == len(panel.queries),
        "Wrong input",
    )
    return Request(list(panel.docs), list(panel.queries))
