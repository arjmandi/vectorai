"""Separate each transfer article, suffix archive and future grading index."""

import csv
from collections import defaultdict
from dataclasses import dataclass

from .folio_data import BASE, CLOSE, HEAD, OPEN, ROOT, digest, fetch, query, store, suffixes

HERE = BASE / "vantage"
OUTPUT = ROOT / "results"
SIZES = dict(train=(32, 523), dev=(29, 534))
STEM = "vantage/"


def require(condition, reason="Invalid article or request"):
    if not condition:
        raise ValueError(reason)


def group(records):
    articles = {}
    sets = defaultdict(set)
    requests = defaultdict(list)
    used = set()
    for item in records:
        if item["source"] == "Gutenberg":
            continue
        key = item["article_id"]
        pair = item["source"], item["article"].strip()
        require(bool(pair[1]) and articles.setdefault(key, pair) == pair)
        mark = item["set_unique_id"]
        require(mark not in sets[key])
        sets[key].add(mark)
        for q in item["questions"]:
            identity = q["question_unique_id"]
            require(identity not in used)
            used.add(identity)
            requests[key].append((identity, query(q["question"], q["options"])))
    require(articles.keys() == requests.keys() == sets.keys())
    require(all(len(s) == 2 for s in sets.values()))
    require(len({v for _, v in articles.values()}) == len(articles))
    order = sorted(articles, key=lambda x: digest(f"vantage/v1/{x}".encode()))
    return [(*articles[k], sorted(requests[k])) for k in order]


def write(name, rows, check=False, folder=OUTPUT):
    import io

    require(rows and all(tuple(r) == tuple(rows[0]) for r in rows))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out = buf.getvalue().encode()
    file = folder / ("vantage_" + name + ".csv")
    if check or file.exists():
        require(file.read_bytes() == out, "Mismatch at " + name)
    else:
        file.write_bytes(out)


def table(name, folder=OUTPUT):
    with (folder / ("vantage_" + name + ".csv")).open(newline="") as s:
        return list(csv.DictReader(s))


def produce(split, unit, entry, encode):
    domain, text, requests = entry
    prefix = encode(OPEN + HEAD + text + "\n\n")
    tails = suffixes(text, requests, encode, prefix)
    require(min(map(len, tails)) > 1 and len(prefix) > 1024)
    require(all(t == encode(x + CLOSE) for t, (_, x) in zip(tails, requests, strict=True)))
    return dict(
        split=split,
        article=unit,
        source=domain,
        n=len(tails),
        prefix=len(prefix),
        ask=sum(map(len, tails)),
        largest=max(map(len, tails)),
        doc=store(STEM + split, f"{unit:03d}.doc", prefix),
        questions=store(STEM + split, f"{unit:03d}.ask", tails),
        index=store(STEM + split, f"{unit:03d}.index", [key for key, _ in requests]),
    )


@dataclass(frozen=True)
class Article:
    split: str
    number: int
    doc: str
    questions: str
    index: str

    def get(self, kind, expected):
        return fetch(STEM + self.split, f"{self.number:03d}.{kind}", expected)

    def prefix(self):
        return self.get("doc", self.doc)

    def tails(self):
        return self.get("ask", self.questions)

    def keys(self):
        return self.get("index", self.index)

    @property
    def seed(self):
        require(self.split == "dev" or (self.split, self.number) == ("train", 0))
        return 271901 + (self.number if self.split == "dev" else -1)

    @property
    def name(self):
        return f"{self.split}-{self.number:03d}"


def articles(split):
    rows = [r for r in table("inputs") if r["split"] == split]
    require((len(rows), sum(int(r["n"]) for r in rows)) == SIZES[split])
    require([int(r["article"]) for r in rows] == list(range(len(rows))))
    return [Article(split, i, r["doc"], r["questions"], r["index"]) for i, r in enumerate(rows)]
