"""Live work for a fixed statement menu. No reference labels are needed."""

import gzip
import json
from dataclasses import dataclass

import numpy as np

from .clause_bert import Combine, prepare
from .clause_data import CACHE, Book, Library, batches
from .clause_exit import describe, staged
from .obligation import Inputs, odds
from .show_evidence import CAPS, render

MILESTONES = (1, 2, 4, 8, 17)


def extract(book, ids):
    ptr = np.r_[0, np.diff(book.ptr)[ids].cumsum()]

    def take(x):
        return tuple(x[i] for i in ids)

    spans = tuple(s for i in ids for s in book.spans[book.rows[i]])
    return Book(
        book.name, book.keys, book.claims, take(book.identifiers), take(book.text), spans, ptr
    )


@dataclass
class Use:
    windows: int = 0
    tokens: int = 0
    padded: int = 0
    layer_tokens: int = 0
    padded_layer: int = 0
    early: int = 0
    late: int = 0
    batches: int = 0
    cache_peak: int = 0
    selects: tuple = ()


class SharedReader:
    def __init__(self, net, key):
        self.net, self.key = net, key

    def prepare(self, book, documents):
        self.book = book
        self.groups = [x[0] for x in Library(book).options]
        self.work = Use()
        self.x = None

    def buy(self, start, stop):
        if self.x is not None:
            return self.x
        from .clause_net import predict

        n = self.book.ptr[-1]
        if self.key == "full":
            all_packs = [v for g in self.groups for v in g]
            b = batches(all_packs)
            logits = predict(self.net, b, n)
            pa = sum(len(g) * max(map(len, g)) for g in b)
            count = describe(self.groups, all_packs)
            self.work = Use(
                len(all_packs),
                count["first"],
                pa,
                count["layer_tokens"],
                12 * pa,
                len(all_packs),
                len(all_packs),
                len(b),
            )
        else:
            logits, opened, c = staged(self.net, self.groups, n, self.key)
            self.work = Use(
                c["windows"],
                c["first"],
                0,
                c["layer_tokens"],
                c["padded"],
                c["early"],
                c["late"],
                c["early_batches"] + c["late_batches"],
                c["cache_peak"],
                tuple(p.spans[0] for p in opened),
            )
            self.work.padded = sum(
                len(g) * max(map(len, g))
                for k in range(0, len(self.groups), 8)
                for g in batches([v for d in self.groups[k : k + 8] for v in d])
            )
        self.x = Inputs.shared(self.book, logits)
        return self.x


class ExternalReader:
    def __init__(self, net):
        self.net = net

    def prepare(self, book, documents):
        self.book = book
        self.steps = prepare(documents, book.keys, book.claims)
        self.output = Combine(len(book), book.ptr[-1])
        self.work = Use()
        self.active = 0

    def buy(self, start, stop):
        if not self.active == start < stop <= 17:
            raise ValueError("Only incremental public requests")
        w = self.work
        new = [x for x in self.steps if start <= x.topic < stop]
        for j in range(0, len(new), 4):
            batch = new[j : j + 4]
            self.output.add(batch, *self.net(batch))
            w.batches += 1
        w.windows += len(new)
        w.tokens += sum(len(v.ids) for v in new)
        w.padded += len(new) * 512
        w.layer_tokens = 12 * w.tokens
        w.padded_layer = 12 * w.padded
        w.late = w.early = w.windows
        a, b = self.output.finish(strict=stop == 17)
        if not (self.output.mass[:, :stop] > 0).all() or self.output.mass[:, stop:].any():
            raise ValueError("Partial visibility violation")
        self.active = stop
        return Inputs.external(self.book, odds(a), np.log(np.clip(b, 1e-14, 1)))


class LexicalReader:
    def __init__(self, vectorizers, combine):
        self.maps = vectorizers()
        self.combine = combine
        with gzip.open(CACHE / "lexical.json.gz", "rt") as f:
            vocab = json.load(f)
        with np.load(CACHE / "lexical.npz") as params:
            self.a, self.b = params["a"], params["b"]
            for vector, v, k in zip(self.maps, vocab, ["word", "char"], strict=True):
                vector.vocabulary = v
                vector.idf_ = params[k]

    def prepare(self, book, documents):
        self.book = book
        self.spans = self.combine([m.transform(book.spans) for m in self.maps])
        self.text = self.combine([m.transform(book.text) for m in self.maps])
        self.work = Use()
        self.x = None

    def buy(self, start, stop):
        if self.x is None:
            s = self.spans @ self.a[:-1, :, 0] + self.a[-1, :, 0]
            c = (self.text @ self.b[:-1].reshape(self.text.shape[1], -1)).reshape(
                len(self.book), 17, 3
            ) + self.b[-1]
            self.x = Inputs.external(self.book, s.astype(float), c.astype(float))
        return self.x


def display(book, d, method, start, stop):
    caps = CAPS["word"]
    mask = np.empty((len(caps), len(book.spans), stop - start), bool)
    for h in range(start, stop):
        for r in book.rows:
            mask[:, r, h - start] = render(
                method,
                d["p"][r, h],
                d["q"][r, h],
                d["prob"][r, h],
                d["raw"][r, h],
                book.words[r],
                caps,
            )
    if np.any(mask[:-1] & ~mask[1:]):
        raise ArithmeticError("Broken nesting")
    return mask


def respond(book, d, mask, start):
    """Emit the actual text for every level with source local coordinates."""
    payload = []
    for i, r in enumerate(book.rows):
        spans = book.spans[r]
        for j in range(mask.shape[2]):
            levels = [[(int(k), spans[k]) for k in np.flatnonzero(z)] for z in mask[:, r, j]]
            payload.append(
                (book.identifiers[i], book.keys[j + start], int(d["guess"][i, j + start]), levels)
            )
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
