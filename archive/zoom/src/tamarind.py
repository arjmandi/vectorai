"""Inputs and independent lexical pooling for retrieving from the reader itself."""

import json
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .data import CACHE
from .guten import check
from .rowan_data import DATA, FIT, digest

HOME = CACHE / "tamarind"
BLOCKS = (*FIT, "tune", "check")
SIDES = ("doc", "query")
DEPTHS = (0, 3, 6, 9, 12)
POOLS = ("mean", "idf")
VOCAB = 30522
WIDTH = 384


def fingerprint(*arrays):
    h = sha256()
    for a in map(np.ascontiguousarray, arrays):
        check(a.dtype.kind in "biuf")
        h.update(str((a.shape, a.dtype.str)).encode("ascii") + b"\x00")
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def read_strings(part):
    check(part in BLOCKS)
    raw = json.loads((DATA / (part + ".json")).read_bytes())
    check(set(raw) == set(SIDES))
    for strings in raw.values():
        check(len(strings) and all(isinstance(s, str) and s.strip() for s in strings))
    return raw


def role(side):
    check(side in SIDES)
    return 2 if side == "doc" else 1


def input_path(part, side):
    check(part in BLOCKS and side in SIDES)
    return DATA / f"{part}_{side}.npz"


@dataclass(frozen=True)
class Lexical:
    ids: np.ndarray
    ptr: np.ndarray
    slots: np.ndarray

    @classmethod
    def load(cls, part, side):
        with np.load(input_path(part, side)) as f:
            return cls(f["ids"].astype("i"), f["ptr"].astype("i8"), f["slots"].astype("i"))

    def __post_init__(self):
        check(self.ids.ndim == self.ptr.ndim == 1 and len(self.ptr) > 1)
        check(self.ptr[0] == 0 and self.ptr[-1] == len(self.ids))
        check(self.ids.dtype.kind == self.ptr.dtype.kind == self.slots.dtype.kind == "i")
        check((self.length > 0).all() and (self.length <= 382).all())
        check((self.ids > 0).all() and (self.ids < VOCAB).all())
        check(self.slots.shape == (len(self.ids), 2) and (self.slots[:, 0] >= 0).all())
        check((self.slots[:, 0] < self.slots[:, 1]).all())

    @property
    def length(self):
        return np.diff(self.ptr)

    def verify(self, texts, tokenizer, side):
        """Re-tokenize independently without separators or truncation, then check every prefix."""
        check(len(texts) == len(self.length))
        lengths = self.length
        lost = 0
        clipped = 0
        peak = 0
        for start in range(0, len(texts), 256):
            seq = tokenizer.encode_batch(texts[start : start + 256], add_special_tokens=False)
            for i, t in enumerate(seq, start):
                s = slice(*self.ptr[i : i + 2])
                n = lengths[i]
                k = len(t.ids)
                check(n == min(k, 382))
                check(np.array_equal(self.ids[s], t.ids[:n]))
                check(np.array_equal(self.slots[s], t.offsets[:n]))
                check(self.slots[s, 1].max() <= len(texts[i]))
                peak = max(peak, k)
                lost += int(k - n)
                clipped += int(k > n)
        return dict(
            rows=len(texts),
            lexical=len(self.ids),
            clipped=clipped,
            lost=lost,
            longest=peak,
            peak=int(lengths.max()),
            active=len(self.ids) + (role(side) + 1) * len(texts),
            sha_tokens=fingerprint(self.ids, self.ptr, self.slots),
        )

    def idf(self):
        counts = np.zeros(VOCAB, dtype="i")
        for a, b in zip(self.ptr[:-1], self.ptr[1:], strict=True):
            counts[np.unique(self.ids[a:b])] += 1
        check(counts[0] == 0 and counts.max() < len(self.ptr))
        return (0.25 + np.log(len(self.ptr) / (counts + 1))).astype("f")

    def pack(self, select, side, idf):
        """Return independent sequences. Only real lexical rows participate in the two means."""
        pad = role(side)
        subset = np.asarray(select)
        check(subset.ndim == 1 and subset.dtype.kind == "i" and len(subset))
        check((subset >= 0).all() and (subset < len(self.ptr) - 1).all())
        check(idf.shape == (VOCAB,) and np.isfinite(idf).all() and (idf > 0).all())
        sizes = self.ptr[subset + 1] - self.ptr[subset]
        width = int((sizes.max() + pad + 8) // 8) * 8
        ids = np.zeros((len(subset), width), "i")
        weights = np.zeros((len(subset), len(POOLS), width), "f")
        ty = np.zeros_like(ids)
        pos = np.arange(width, dtype="i")
        ids[:, 0] = 101
        if side == "doc":
            ids[:, 1] = 102
            ty[:, pad:] = 1
            pos[1:] += 14
        for j, i in enumerate(subset):
            row = self.ids[slice(*self.ptr[i : i + 2])]
            s = slice(pad, pad + len(row))
            ids[j, s] = row
            ids[j, s.stop] = 102
            weights[j, 0, s] = 1
            weights[j, 1, s] = idf[row]
        weights /= weights.sum(2, keepdims=True)
        check(pos.max() < 512 and np.allclose(weights.sum(2), 1, atol=1e-6))
        return ids, ty, pos, weights


def verify_corpus():
    from tokenizers import BertWordPieceTokenizer

    from .data import squad

    t = BertWordPieceTokenizer(str(CACHE / "reader/vocab.txt"), lowercase=True)._tokenizer
    t.no_padding()
    t.no_truncation()
    tokenizer = digest(CACHE / "reader/vocab.txt")
    weights = digest(CACHE / "reader/model.safetensors")
    config = digest(CACHE / "reader/config.json")
    seen = (set(), set(), set())
    result = []
    overlap = []
    for part in BLOCKS:
        strings = read_strings(part)
        panel = squad(part)
        check(strings == dict(doc=panel.docs, query=panel.queries))
        sets = (set(panel.title), set(strings["doc"]), set(strings["query"]))
        check(len(sets[0]) == 48 and len(panel.ids) == len(set(panel.ids)))
        for k, (old, data) in enumerate(zip(seen, sets, strict=True)):
            overlap.append(
                dict(
                    part=part,
                    kind=("articles", *SIDES)[k],
                    distinct=len(data),
                    overlap=len(old & data),
                    earlier=len(old),
                )
            )
            old.update(data)
        for side in SIDES:
            x = Lexical.load(part, side)
            if side == "doc":
                idf = x.idf()
            result.append(
                dict(
                    part=part,
                    side=side,
                    **x.verify(strings[side], t, side),
                    idf=fingerprint(idf),
                    tokenizer=tokenizer,
                    weights=weights,
                    config=config,
                    strings=digest(DATA / f"{part}.json"),
                    cache=digest(input_path(part, side)),
                )
            )
    return dict(inputs=result, overlap=overlap)
