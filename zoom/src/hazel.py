"""A quote address in an unmarked book. The model never owns the source words."""

import gzip
import json
import re
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .folio_data import FOLDER
from .orchid import HASH
from .petal import check
from .tulip import ROOT, digest, literal_tokenizer

HOME = ROOT / "tmp" / "hazel"
MAX = 6
END = 151645
FRONT = (151644, 872, 198)
BACK = (END, 198, 151644, 77091, 198)
WORD = re.compile(r"\S+")
ASK = (
    "Find one continuous quotation in the excerpts below that gives sufficient evidence to answer the question. "
    "Begin at the start of the relevant sentence when possible. Keep any qualifications and negations. "
    "Copy the original words exactly. Do not combine excerpts, explain or answer in your own words. "
    "After Evidence: give only the quotation, with no added quotation marks, and stop.\n\n"
)
GAP = "\n\n[Next excerpt]\n\n"


def tokenizer():
    check(digest(FOLDER / "tokenizer.json") == HASH)
    return literal_tokenizer(FOLDER / "tokenizer.json")


def merge(intervals):
    """Coalesce within a source piece only. Rank by the first neighborhood proposing it."""
    out = []
    for p, a, b, r in sorted(intervals):
        check(p >= 0 and 0 <= a < b and r >= 0)
        if out and out[-1][0] == p and a <= out[-1][2]:
            _, lo, hi, rank = out[-1]
            out[-1] = (p, lo, max(hi, b), min(rank, r))
        else:
            out.append((p, a, b, r))
    return sorted(out, key=lambda v: v[-1])


def checked(t, text):
    y = t.encode(text, add_special_tokens=False).ids
    check(y and max(y) < 151643 and t.decode(y, skip_special_tokens=False) == text)
    return y


def prefill(t, question, pieces):
    check(question.strip() and pieces)
    text = ASK + "Question\n" + question + "\n\nExcerpts\n" + GAP.join(p[-1] for p in pieces)
    text += "\n\nQuestion\n" + question + "\n\nCopy one continuous supporting quotation."
    body = checked(t, text)
    ids = [*FRONT, *body, *BACK, *checked(t, "Evidence:")]
    check(len(ids) < 32000)
    return ids


def parts(pieces):
    for piece, (p, a, b, r, text) in enumerate(pieces):
        spans = list(WORD.finditer(text))
        check(b - a == len(spans) > 0 and spans[0].start() == 0 and spans[-1].end() == len(text))
        for k, m in enumerate(spans):
            yield piece, a + k, m.start(), p, r


def prefix(ids):
    check(ids and max(ids) < 151643)
    return (ids + [END] * MAX)[:MAX]


def targets(t, pieces):
    rows = []
    for idx, word, begin, p, rank in parts(pieces):
        text = " " + pieces[idx][-1][begin:]
        ids = checked(t, text)
        rows.append([word, idx, begin, p, rank, len(ids), *prefix(ids)])
    a = np.asarray(rows, "i")
    check(len(np.unique(a[:, 0])) == len(a))
    return a


def tail(t, pieces, row):
    """The terminal position at each whole word. Zero marks an unrepresentable cut."""
    a, j, start, p, rank, n = map(int, row[:6])
    q, lo, hi, priority, body = pieces[j]
    check(q == p and lo <= a < hi and priority == rank)
    text = " " + body[start:]
    item = t.encode(text, add_special_tokens=False)
    ids = item.ids
    check(
        len(ids) == n
        and np.array_equal(prefix(ids), row[6:])
        and t.decode(ids, skip_special_tokens=False) == text
    )
    right = {e: i + 1 for i, (_, e) in enumerate(item.offsets)}
    stops = []
    for m in WORD.finditer(text):
        k = right.get(m.end(), 0)
        if k and t.decode(ids[:k], skip_special_tokens=False) != text[: m.end()]:
            k = 0
        stops.append(k)
    check(len(stops) == hi - a and stops[-1] == n)
    return ids, stops


def input_file(book):
    return HOME / (str(book) + "-input.json.gz")


def write_file(book, rows):
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    f = input_file(book)
    if not f.exists():
        part = f.with_suffix(".pending")
        part.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
        part.replace(f)
    check(gzip.decompress(f.read_bytes()) == data)
    return sha256(data).hexdigest()


def read_file(book, key):
    raw = gzip.decompress(input_file(book).read_bytes())
    check(sha256(raw).hexdigest() == key)
    return json.loads(raw)


@dataclass
class Tree:
    # Every node pools starts sharing the identical copied token prefix.
    tokens: list
    edges: list
    members: list
    reached: np.ndarray

    @classmethod
    def make(cls, prefixes, limit=MAX):
        n, width = prefixes.shape
        check(n > 0 and 1 <= limit <= width <= MAX and prefixes.dtype.kind in "iu")
        check((prefixes >= 0).all() and (prefixes[:, 0] != END).all())
        tokens = [()]
        edges = [{}]
        members = [np.arange(n)]
        reached = np.zeros((n, limit + 1), "i")
        for k, x in enumerate(tokens):
            i = members[k]
            level = len(x)
            if level >= limit or (x and x[-1] == END) or (x and len(i) == 1):
                continue
            values = prefixes[i, level]
            order = np.argsort(values, kind="stable")
            boundaries = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1, len(i)]
            for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
                z = i[order[a:b]]
                h = int(values[order[a]])
                next_id = len(tokens)
                tokens.append((*x, h))
                edges.append({})
                members.append(z)
                edges[k][h] = next_id
                reached[z, level + 1 :] = next_id
        for k, x in enumerate(tokens):
            i = members[k]
            check(np.all(reached[i, len(x)] == k))
            check(not edges[k] or sum(len(members[j]) for j in edges[k].values()) == len(i))
        return cls(tokens, edges, members, reached)

    def parents(self):
        return [k for k, e in enumerate(self.edges) if e]

    def resolution(self):
        sizes = np.array([len(i) for i in self.members])
        number = sizes[self.reached]
        check((np.diff(number, axis=1) <= 0).all())
        return number
