"""Build the document, calibration requests, test suffixes and grading files separately."""

import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT.parent / "bookfield/tmp/qwen"
BASE = ROOT / "tmp/folio"
ZIP = BASE / "QuALITY.v1.0.1.zip"
ARCHIVE = "58552970c3dc4fe199654579e9f74139becd90fca61ddc2eb0b0d82cbb437341"
SPLITS = {"train": (118, 2000), "dev": (86, 1552)}
LETTERS = "ABCD"
HEAD = "Read the passage below.\n\n"
DIVIDER = "\n\n"
OPEN = "<|im_start|>user\n"
CLOSE = "<|im_end|>\n<|im_start|>assistant\n"
REMINDER = "Repeat the previous context."
REPLY = "Answer the question using the passage. Return just the letter A, B, C or D."
KEEP_LEFT = 16
KEEP_RIGHT = 8


def digest(b):
    return hashlib.sha256(b).hexdigest()


def query(text, options):
    if len(options) != 4 or not text.strip() or any(not x.strip() for x in options):
        raise ValueError("Invalid multiple-choice question")
    return (
        "Question: "
        + text.strip()
        + "\n"
        + "\n".join(
            f"{letter}. {value.strip()}" for letter, value in zip(LETTERS, options, strict=True)
        )
        + "\n"
        + REPLY
    )


def collect(records):
    """Match the two authors by source. Never combine records across splits."""
    articles = {}
    questions = defaultdict(list)
    identities = set()
    pairs = set()
    for x in records:
        if x["source"] != "Gutenberg":
            continue
        key = x["article_id"]
        article = x["article"].strip()
        if not article or articles.setdefault(key, article) != article:
            raise ValueError("Conflicting document versions")
        pair = (key, x["set_unique_id"])
        if pair in pairs:
            raise ValueError("Duplicate set")
        pairs.add(pair)
        for q in x["questions"]:
            qid = q["question_unique_id"]
            if qid in identities:
                raise ValueError("Duplicate request")
            identities.add(qid)
            questions[key].append((qid, query(q["question"], q["options"])))
    if sorted(articles) != sorted(questions) or len(set(articles.values())) != len(articles):
        raise ValueError("Duplicate or missing material")
    if any(sum(k == key for k, _ in pairs) != 2 for key in articles):
        raise ValueError("Expected two independent question sets")
    order = sorted(articles, key=lambda k: digest(("vectorai-folio-v1/" + str(k)).encode()))
    return [(articles[k], sorted(questions[k])) for k in order]


def data(split):
    if split not in SPLITS or digest(ZIP.read_bytes()) != ARCHIVE:
        raise ValueError("Wrong official source or split")
    with zipfile.ZipFile(ZIP) as reader:
        return [json.loads(line) for line in reader.open("QuALITY.v1.0.1.htmlstripped." + split)]


def document(text, encode):
    """This path receives an article and tokenizer only."""
    s = OPEN + HEAD + text + DIVIDER
    ids = encode(s)
    repeat = encode(REMINDER + CLOSE + text)
    if ids + repeat != encode(s + REMINDER + CLOSE + text):
        raise ValueError("Unstable calibration boundary")
    return dict(prefix=ids, repeat=repeat)


def suffixes(text, requests, encode, ids):
    result = []
    for _, q in requests:
        tail = encode(q + CLOSE)
        if ids + tail != encode(OPEN + HEAD + text + DIVIDER + q + CLOSE):
            raise ValueError("Unstable request boundary")
        result.append(tail)
    return result


def pack(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def store(split, part, items):
    path = BASE / split / part
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = pack(items)
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Refusing to overwrite a different archive")
    path.write_bytes(raw)
    return digest(raw)


def fetch(split, part, expected):
    raw = (BASE / split / part).read_bytes()
    if digest(raw) != expected:
        raise ValueError("Inventory mismatch")
    return json.loads(raw)
