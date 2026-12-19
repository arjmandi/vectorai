"""Whole-document quotation training. Keep the token/source map through windowing."""

import hashlib
import json
import re
import string
from dataclasses import dataclass
from functools import cache, lru_cache
from zipfile import ZipFile

import numpy as np

from .data import CACHE

DIR = CACHE / "enumerate"
SIZES = {"train": 15690, "valid": 1959, "test": 1959}
ARCHIVES = {
    False: "MultiSpanQA_data",
    True: "MultiSpanQA_expand_data",
}
TAGS = ("O", "B", "I")
ARTICLE = re.compile(r"\b(a|an|the)\b")
PUNCT = str.maketrans("", "", string.punctuation)


def normalize(text):
    return " ".join(ARTICLE.sub(" ", text.lower().translate(PUNCT)).split())


def fingerprint(words):
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Request:
    question: tuple
    words: tuple

    @property
    def held(self):
        return int(fingerprint(self.words), 16) % 10 == 0


@dataclass(frozen=True)
class Example:
    key: str
    x: Request
    tags: tuple


def records(split, expanded=True, labeled=True):
    if split not in SIZES or (split == "test" and labeled):
        raise ValueError("This partition is not labeled")
    archive = ARCHIVES[expanded]
    with ZipFile(DIR / (archive + ".zip")) as z:
        rows = json.loads(z.read(f"{archive}/{split}.json"))["data"]
    if len(rows) != SIZES[split] // (1 if expanded else 3):
        raise ValueError("Unexpected release size")
    seen = set()
    for r in rows:
        k = r["id"]
        x = Request(tuple(r["question"]), tuple(r["context"]))
        if k in seen or not x.words or not x.question:
            raise ValueError("Empty or duplicated example key")
        seen.add(k)
        lab = tuple(TAGS.index(z) for z in r["label"]) if labeled else ()
        if labeled and len(lab) != len(x.words):
            raise ValueError("Words missing tags")
        yield Example(k, x, lab)


def intervals(tags):
    """As in the evaluator, an orphan I starts a new answer."""
    spans = []
    left = None
    for i, t in enumerate(tags):
        if t not in (0, 1, 2):
            raise ValueError("Invalid tag")
        if t != 2 and left is not None:
            spans.append((left, i))
            left = None
        if t == 1 or (t == 2 and left is None):
            left = i
    if left is not None:
        spans.append((left, len(tags)))
    return tuple(spans)


def strings(x, spans):
    return [" ".join(x.words[i:j]) for i, j in spans]


def canonical(x, spans):
    return frozenset(normalize(s) for s in strings(x, spans))


@cache
def tokenizer():
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    t = Tokenizer(
        models.WordPiece.from_file(str(CACHE / "reader" / "vocab.txt"), unk_token="[UNK]")
    )
    t.normalizer = normalizers.BertNormalizer(lowercase=True)
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return t


@lru_cache(maxsize=180000)
def word(text):
    return tuple(tokenizer().encode(text, add_special_tokens=False).ids) or (100,)


@dataclass
class Input:
    pieces: tuple
    first: np.ndarray
    last: np.ndarray
    owner: np.ndarray
    offset: int

    def work(self):
        return max(map(len, self.pieces)), len(self.pieces)

    def verify(self, words):
        if len(words) != len(self.owner):
            raise ValueError("Word dropped by windowing")
        for i, j in enumerate(self.owner):
            t = self.pieces[j][self.first[i] : 1 + self.last[i]]
            if not np.array_equal(t, words[i]):
                raise ArithmeticError("Wrong source position")


def arrange(question, words, width=512, overlap=96):
    """Window over full words. Keep the observation with most balanced context."""
    prefix = (101, *question, 102)
    offset = len(prefix)
    room = width - offset - 1
    n = len(words)
    length = np.fromiter(map(len, words), dtype=np.int64, count=n)
    if n == 0 or length.min() <= 0 or length.max() > room or not 0 <= overlap < room:
        raise ValueError("One word or the question does not fit the window")
    ptr = np.r_[0, length.cumsum()]
    ids = np.fromiter((k for seq in words for k in seq), dtype=np.int32, count=int(ptr[-1]))
    a = 0
    inputs = []
    inside = np.full(n, -1, "i")
    owner = np.full(n, -1, "i")
    first = np.zeros(n, "i")
    while a < n:
        b = int(np.searchsorted(ptr, ptr[a] + room, side="right") - 1)
        if b <= a:
            raise ValueError("No progress")
        left = ptr[a:b] - ptr[a]
        right = ptr[b] - ptr[a + 1 : b + 1]
        value = np.minimum(left, right)
        keep = value > inside[a:b]
        inside[a:b][keep] = value[keep]
        first[a:b][keep] = offset + left[keep]
        owner[a:b][keep] = len(inputs)
        inputs.append(
            np.concatenate((np.asarray(prefix, "i"), ids[ptr[a] : ptr[b]], np.array([102], "i")))
        )
        if b == n:
            break
        a = max(a + 1, int(np.searchsorted(ptr, ptr[b] - overlap)))
    if np.any(owner < 0):
        raise ArithmeticError("Coverage gap")
    return Input(tuple(inputs), first, (first + length - 1).astype("i"), owner, offset)


def encode(x, verify=False):
    if not isinstance(x, Request):
        raise TypeError("Only inference inputs may be encoded")
    question = tuple(t for a in x.question for t in word(a))
    words = [word(s) for s in x.words]
    p = arrange(question, words)
    if verify:
        p.verify(words)
    return p


def pack(inputs):
    if not inputs:
        raise ValueError("No requests")
    b = len(inputs)
    n = max(len(p.owner) for p in inputs)
    w = max(max(map(len, p.pieces)) for p in inputs)
    m = sum(len(p.pieces) for p in inputs)
    ids = np.zeros((m, w), np.int64)
    shape = np.zeros_like(ids)
    locs = np.zeros((3, b, n), np.int64)
    mask = np.zeros((b, n), bool)
    k = 0
    for i, p in enumerate(inputs):
        size = len(p.owner)
        mask[i, :size] = True
        locs[0, i, :size] = k + p.owner
        locs[1, i, :size] = p.first
        locs[2, i, :size] = p.last
        for seq in p.pieces:
            ids[k, : len(seq)] = seq
            shape[k, : p.offset] = 1
            shape[k, p.offset : len(seq)] = 2
            k += 1
    return ids, shape, locs, mask


def supervision(examples, width):
    tags = np.full((len(examples), width), -100, np.int64)
    target = np.zeros((len(examples), width, 2), bool)
    for k, item in enumerate(examples):
        if not item.tags or len(item.tags) != len(item.x.words):
            raise ValueError("A fitting batch needs labels")
        tags[k, : len(item.tags)] = item.tags
        for a, b in intervals(item.tags):
            tags[k, a] = 1
            target[k, a, 0] = True
            target[k, b - 1, 1] = True
    return tags, target
