"""Question inventories from public archives. Keep source and answer keys separate."""

import hashlib
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .data import CACHE

HOME = CACHE / "checklists"
RELEASES = {
    "multirc.tar.gz": (
        "https://www.eraserbenchmark.com/zipped/multirc.tar.gz",
        "7d3364fad630d0949b40cc5c4b9fd7fac0ec9ebb3a31ffa92a491e3883edd826",
    ),
    "data.zip": (
        "https://raw.githubusercontent.com/The-Atticus-Project/cuad/"
        "67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/data.zip",
        "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a",
    ),
    "audit.tar": (
        "https://arxiv.org/src/2609.13274v1",
        "1a830e8969fa6520e9bbf039777c2ee70b140c960a538292caacf32d711f17d1",
    ),
}


def verified(name):
    path = HOME / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != RELEASES[name][1]:
            raise ValueError(f"Unverified release of {name}")
    return path


def checksum(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


@dataclass(frozen=True)
class Request:
    parts: tuple
    questions: tuple
    candidates: tuple = ()

    @property
    def cost(self):
        cost = np.array([len(t.split()) for t in self.parts], "i")
        if not len(cost) or np.any(cost < 1):
            raise ValueError("Empty quotation")
        return cost

    @property
    def fingerprint(self):
        return checksum(" ".join(self.parts))

    @property
    def shape(self):
        return len(self.parts), len(self.questions)


@dataclass(frozen=True)
class Truth:
    # Each tuple lists inclusive start, exclusive end pairs of required source cells.
    spans: tuple

    def marked(self, n):
        out = np.zeros((n, len(self.spans)), bool)
        for j, group in enumerate(self.spans):
            for a, b in group:
                if not 0 <= a < b <= n:
                    raise ValueError("Invalid source requirement")
                out[a:b, j] = True
        return out

    def hits(self, shown):
        """One entire annotation, including all its words. Count at most once per question."""
        if shown.shape[-1] != len(self.spans):
            raise ValueError("Wrong number of questions")
        out = np.zeros(shown.shape[:-2] + shown.shape[-1:], bool)
        for j, group in enumerate(self.spans):
            for a, b in group:
                if not 0 <= a < b <= shown.shape[-2]:
                    raise ValueError("Bad annotation")
                out[..., j] |= shown[..., a:b, j].all(-1)
        return out


def multirc(split):
    if split not in ("train", "val", "test"):
        raise ValueError("Unknown MultiRC panel")
    records = defaultdict(dict)
    with tarfile.open(verified("multirc.tar.gz")) as archive:
        for line in archive.extractfile(f"multirc/{split}.jsonl"):
            row = json.loads(line)
            name, number, _ = row["annotation_id"].rsplit(":", 2)
            query, _ = row["query"].split(" || ", 1)
            (rationale,) = row["evidences"]
            proof = []
            for part in rationale:
                if part["docid"] != name or part["end_sentence"] != part["start_sentence"] + 1:
                    raise ValueError("Unexpected sentence coordinates")
                proof.append((part["start_sentence"], tuple(part["text"].split())))
            value = (query, tuple(sorted(proof)))
            if not proof or records[name].setdefault(int(number), value) != value:
                raise ValueError("Missing or inconsistent MultiRC annotations")
        examples = []
        for name, inventory in sorted(records.items()):
            lines = archive.extractfile("multirc/docs/" + name).read().decode().splitlines()
            inputs, keys = [], []
            for _, (query, spans) in sorted(inventory.items()):
                if any(tuple(lines[i].split()) != words for i, words in spans):
                    raise ValueError("Sentence location disagrees with source")
                inputs.append(query)
                keys.append(tuple((i, i + 1) for i, _ in spans))
            req = Request(tuple(lines), tuple(inputs))
            if len(req.cost) != len(lines):
                raise ValueError("Check input boundaries")
            examples.append((req, Truth(tuple(keys))))
    return examples


class Cells:
    """Map all and only nonspace words touched by a half-open character interval."""

    def __init__(self, source, width=8):
        if width < 1:
            raise ValueError("Positive width required")
        self.width = width
        self.source = source
        words = [m.span() for m in re.finditer(r"\S+", source)]
        if not words:
            raise ValueError("No source words")
        self.lo, self.hi = np.array(words, dtype="i").T
        self.parts = tuple(
            source[self.lo[i] : self.hi[min(i + width, len(words)) - 1]]
            for i in range(0, len(words), width)
        )

    def interval(self, start, end):
        if not 0 <= start < end <= len(self.source):
            raise ValueError("Incorrect character offsets")
        first = int(self.hi.searchsorted(start, "right"))
        stop = int(self.lo.searchsorted(end, "left"))
        if first >= stop:
            return None
        return first // self.width, (stop - 1) // self.width + 1


def sources(split):
    name = {"train": "train_separate_questions", "test": "test"}[split]
    with zipfile.ZipFile(verified("data.zip")) as source:
        raw = source.read(name + ".json")
    rows = json.loads(raw)["data"]
    by_title = {p["title"]: p["paragraphs"][0] for p in rows}
    if len(by_title) != len(rows) or any(len(row["paragraphs"]) != 1 for row in rows):
        raise ValueError("Expected one contract per title")
    return by_title, hashlib.sha256(raw).hexdigest()


def official(split, digest):
    name = "test_predictions_ZET-EVAL-R-001" if split == "test" else "validation_predictions"
    with tarfile.open(verified("audit.tar")) as f:
        manifest = json.load(f.extractfile("anc/compact/manifest.json"))
        raw = f.extractfile(f"anc/compact/{name}.json").read()
    checks = {x["compact_path"]: x["compact_sha256"] for x in manifest["files"]}
    if hashlib.sha256(raw).hexdigest() != checks[f"compact/{name}.json"]:
        raise ValueError("Candidate file mismatch")
    out = json.loads(raw)
    info = out["execution"]
    if (
        info["model_revision"] != "217bb9b5c398658157a0d906df3577643507671e"
        or info["input_sha256"] != digest
        or out["format"] != "cuad-prediction-spans-v1"
    ):
        raise ValueError("Unrecognized checkpoint or source")
    predictions = defaultdict(dict)
    for row in out["rows"]:
        # Deliberately drop occurrence id, annotation, and all fields except the ranked list.
        name = out["contracts"][row[0]]
        category = out["categories"][row[2]]
        values = tuple((int(a), int(b), float(delta)) for _, delta, a, b, _ in row[-1])
        if predictions[name].setdefault(category, values) != values:
            raise ValueError("Repeated input had different candidate scores")
    if len(predictions) != len(out["contracts"]) or any(len(v) != 41 for v in predictions.values()):
        raise ValueError("Incomplete question panel")
    return predictions


def annotations(row, categories, cells):
    out = {k: [] for k in categories}
    for qa in row["qas"]:
        key = re.search('"([^"]+)"', qa["question"])[1]
        for ann in qa["answers"]:
            i = ann["answer_start"]
            j = i + len(ann["text"])
            if row["context"][i:j] != ann["text"]:
                raise ValueError("Incorrect reference")
            interval = cells.interval(i, j)
            if interval is None:
                raise ValueError("Empty reference")
            out[key].append(interval)
    if {re.search('"([^"]+)"', q["question"])[1] for q in row["qas"]} != set(out):
        raise ValueError("Unknown category")
    return Truth(tuple(tuple(out[k]) for k in categories))


def cuad(split, other=False):
    if other and split != "train":
        raise ValueError("External training only")
    docs, digest = sources(split)
    pred = official(split, digest)
    cats = tuple(sorted(next(iter(pred.values()))))
    names = sorted(set(docs) - pred.keys()) if other else sorted(pred)
    examples = []
    for name in names:
        doc = docs[name]
        cells = Cells(doc["context"])
        offers = []
        if not other:
            for key in cats:
                spans = []
                for i, j, score in pred[name][key]:
                    span = cells.interval(i, j)
                    if span is not None:
                        spans.append((*span, score))
                offers.append(tuple(spans))
        req = Request(cells.parts, cats, tuple(offers))
        examples.append((req, annotations(doc, cats, cells)))
    return examples
