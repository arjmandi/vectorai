"""Reference-compatible passage layouts with reversible character positions."""

import string
from dataclasses import dataclass

import numpy as np

from .scope_pair import check
from .xp_data import key

MAXLEN = 8190
PAD = 1
SEP = 2
CLS = 0
REMOVE = str.maketrans("", "", string.punctuation)


def normalize(s):
    return " ".join(s.lower().translate(REMOVE).split())


def chunk(text, bounds, j):
    a, b = bounds
    check(0 <= a < b <= len(text))
    raw = text[a:b]
    x = raw.strip()
    start = a + len(raw) - len(raw.lstrip())
    stop = start + len(x)
    check(text[start:stop] == x)
    return ("" if j == 0 else " ") + x, start, stop


def question_ids(s, codec, limit=MAXLEN):
    ids = codec.encode(normalize(s), add_special_tokens=False).ids
    check(0 < len(ids) < limit - 3)
    return [CLS, *ids, SEP]


def layout(prefix, text, bounds, codec, limit=MAXLEN):
    """Emit complete subdocuments. A long individual sentence would need a separate address check."""
    budget = limit - len(prefix) - 1
    check(prefix[0] == CLS and prefix[-1] == SEP and budget > 0)
    full = list(prefix)
    spans = []
    for j, item in enumerate(bounds):
        s, a, b = chunk(text, item, j)
        ids = codec.encode(s, add_special_tokens=False).ids
        if not ids:
            continue
        check(a < b and len(ids) <= budget, "inspect individual sentence length", len(ids), budget)
        if len(full) + len(ids) >= limit:
            check(spans)
            yield full + [SEP], spans
            full, spans = list(prefix), []
        spans.append((a, b, len(full), len(full) + len(ids)))
        full.extend(ids)
    check(spans, "no usable content")
    yield full + [SEP], spans


@dataclass(frozen=True)
class Lines:
    ids: np.ndarray
    ptr: np.ndarray
    doc: np.ndarray
    spans: np.ndarray
    starts: np.ndarray

    @property
    def length(self):
        return np.diff(self.ptr)

    @property
    def n(self):
        return int(self.doc[-1] + 1)

    def verify(self):
        x, p, d, v, m = self.ids, self.ptr, self.doc, self.spans, self.starts
        check(all(z.dtype.kind in "iu" for z in vars(self).values()))
        check(x.ndim == p.ndim == d.ndim == m.ndim == 1 and v.ndim == 2 and v.shape[1] == 4)
        check(
            len(d) + 1 == len(p) == len(m)
            and p[0] == m[0] == 0
            and p[-1] == len(x)
            and m[-1] == len(v)
        )
        check((self.length >= 5).all() and (self.length <= MAXLEN).all() and (np.diff(m) > 0).all())
        check(d[0] == 0 and np.isin(np.diff(d), [0, 1]).all())
        check((x >= 0).all() and (x < 250002).all() and (x != PAD).all())
        check((x[p[:-1]] == CLS).all() and (x[p[1:] - 1] == SEP).all())
        a, b, left, right = v.T
        check((a >= 0).all() and (a < b).all() and (left < right).all())
        check((left[m[:-1]] >= p[:-1] + 3).all() and np.array_equal(right[m[1:] - 1], p[1:] - 1))
        check((x[left[m[:-1]] - 1] == SEP).all())
        pieces = np.repeat(np.arange(len(d)), np.diff(m))
        same = pieces[1:] == pieces[:-1]
        check((right[:-1][same] == left[1:][same]).all())
        same_doc = d[pieces][1:] == d[pieces][:-1]
        check((b[:-1][same_doc] <= a[1:][same_doc]).all())
        return self

    def entry(self, i):
        check(0 <= i < len(self.doc))
        sl = slice(*self.ptr[i : i + 2])
        sv = slice(*self.starts[i : i + 2])
        positions = self.spans[sv].copy()
        positions[:, 2:] -= self.ptr[i]
        return self.ids[sl], positions


def make(items, segments, codec):
    ids, ptr, docs, units, starts = [], [0], [], [], [0]
    empty = 0
    m = 0
    for case in items:
        prefix = question_ids(case.question, codec)
        for text in case.texts:
            missing = sum(int(not c.isspace()) for c in text)
            for x, v in layout(prefix, text, segments[key(text)], codec):
                docs.append(m)
                units.extend((a, b, c + ptr[-1], d + ptr[-1]) for a, b, c, d in v)
                for a, b, _, _ in v:
                    missing -= sum(int(not c.isspace()) for c in text[a:b])
                ids.append(np.asarray(x, dtype="i4"))
                ptr.append(ptr[-1] + len(x))
                starts.append(len(units))
            check(missing >= 0)
            empty += missing
            m += 1
    a = Lines(
        np.concatenate(ids),
        np.asarray(ptr, dtype="i8"),
        np.asarray(docs, dtype="i4"),
        np.asarray(units, dtype="i8"),
        np.asarray(starts, dtype="i8"),
    )
    return a.verify(), empty


def probes(items, mapping, rows, reference):
    """Independently reconstruct the Hugging Face input on 41 documents per panel plus extremes."""
    addresses = [(r.question, t) for r in items for t in r.texts]
    check(len(addresses) == rows.n)
    chosen = np.unique(
        np.r_[
            0,
            rows.n - 1,
            np.linspace(0, rows.n - 1, 41).round().astype(int),
            rows.doc[rows.length.argmax()],
            rows.doc[rows.length.argmin()],
        ]
    )
    check(
        reference.pad_token_id == PAD
        and reference.cls_token_id == CLS
        and reference.sep_token_id == SEP
    )
    blocks = 0
    for i in chosen:
        question, text = addresses[i]
        q = " ".join(
            "".join(c for c in question.lower() if c not in set(string.punctuation)).split()
        )
        start = [CLS] + reference.encode(q, add_special_tokens=False) + [SEP]
        seq = list(start)
        spans = []
        outputs = []
        for j, (a, b) in enumerate(mapping[key(text)]):
            cut = text[a:b].strip()
            part = (" " if j else "") + cut
            tok = reference.encode(part, add_special_tokens=False)
            if not tok:
                continue
            if len(seq) + len(tok) > MAXLEN - 1:
                outputs.append((seq + [SEP], spans))
                seq = list(start)
                spans = []
            origin = text.index(cut, a, b)
            spans.append((origin, origin + len(cut), len(seq), len(seq) + len(tok)))
            seq += tok
        outputs.append((seq + [SEP], spans))
        for t, (x, z) in zip(np.flatnonzero(rows.doc == i), outputs, strict=True):
            actual, edges = rows.entry(t)
            check(
                np.array_equal(x, actual) and np.array_equal(z, edges),
                "HF tokenizer mismatch",
                i,
                t,
            )
            blocks += 1
    return len(chosen), blocks
