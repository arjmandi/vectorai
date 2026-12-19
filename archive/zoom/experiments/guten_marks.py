"""Evaluation only. No strings or human/teacher positions appear in the model inputs."""

import re
from collections import defaultdict
from dataclasses import dataclass

import pyarrow.parquet as pq

from src.data import key
from src.guten import WORD
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .fable_data import RAW
from .guten_data import HASHES, catalog, require


@dataclass(frozen=True)
class Mark:
    target: str
    original: int

    @property
    def length(self):
        return len(self.target.split())


def labels(split):
    # Do not deserialize held-out records by asking for the full release.
    check_seals("GUTEN-PLAN", "GUTEN-DATA", "GUTEN-RANK-PLAN", "GUTEN-OBSERVATIONS")
    ids = [int(m["book"]) for m in catalog(split)]
    file = RAW / "questions.parquet"
    require(digest(file) == HASHES["questions"])
    raw = pq.read_table(
        file,
        columns=["Book ID", "Question", "Chunk ID", "Chunk Must Contain"],
        filters=[("Book ID", "in", ids)],
        use_threads=False,
    ).to_pylist()
    groups = defaultdict(list)
    for r in raw:
        require(r["Book ID"] in ids)
        groups[r["Book ID"]].append(r)
    require(set(groups) == set(ids))
    return groups


def attach(rows, book):
    rows = sorted(rows, key=lambda r: key(r["Question"]))
    require([r["Question"] for r in rows] == book.questions)
    out = []
    for r in rows:
        t = r["Chunk Must Contain"]
        require(t is None or isinstance(t, str))
        if not t or not t.strip():
            t = ""
        label = r["Chunk ID"]
        require(label is None or int(label) == float(label))
        out.append(Mark(t.lower(), -1 if label is None else int(label)))
    return out


def matching(texts, mark):
    return [j for j, t in enumerate(texts) if mark.target and mark.target in t.lower()]


def positions(shelf, mark):
    """Minimal covering word intervals for every occurrence, including repeated hits."""
    if not mark.target:
        return []
    found = set()
    for j in matching(shelf.chunks, mark):
        low = shelf.chunks[j].lower()
        spans = [t.span() for t in WORD.finditer(low)]
        require(len(spans) == shelf.ptr[j + 1] - shelf.ptr[j])
        for h in re.finditer("(?=" + re.escape(mark.target) + ")", low):
            start = h.start()
            stop = start + len(mark.target)
            # If whitespace at the very edge is required, the trimmed view
            # must begin one word earlier or end one word later.
            a = max((i for i, (lft, _) in enumerate(spans) if lft <= start), default=-1)
            b = next((i for i, (_, end) in enumerate(spans) if end >= stop), -1)
            if a < 0 or b < 0:
                continue
            left = int(shelf.ptr[j] + a)
            right = int(shelf.ptr[j] + b + 1)
            require(mark.target in shelf.cut(j, left, right).lower(), "Case-sensitive boundary")
            found.add((left, right, j))
    return sorted(found)


def contained(spans, left, right):
    return any(left <= a and b <= right for a, b, _ in spans)


def verify_window(shelf, left, right, mark, spans):
    """Grade the actual screen, never a concatenation of unrelated passages."""
    text = list(shelf.window(left, right))
    require(sum(len(t.split()) for *_, t in text) == right - left)
    hit = bool(mark.target and any(mark.target in t.lower() for *_, t in text))
    require(hit == contained(spans, left, right), "Address rule differs from displayed text")
    return hit
