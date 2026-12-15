"""Read the authors' corrected public release without exposing answer fields to a reader."""

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass

from .data import CACHE

HOME = CACHE / "twowiki"
URL = "https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1"
DIGEST = "95df2bf56fdabe034e27aebc580e02264232203cf52552f9efe8a919e5529eef"


def stream(f, block=1 << 20):
    """Incrementally parse one JSON array with bounded look-ahead."""
    decoder = json.JSONDecoder()
    text = ""
    pos = 0
    start, expect, end = True, True, False
    while True:
        more = f.read(block)
        text = text[pos:] + more
        pos = 0
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            if end:
                raise ValueError("Text after array")
            if start:
                if text[pos] != "[":
                    raise ValueError("Expected top-level array")
                pos += 1
                start = False
            elif text[pos] == "]":
                if expect:
                    raise ValueError("Unexpected empty entry")
                pos += 1
                end = True
            elif not expect:
                if text[pos] != ",":
                    raise ValueError("Expected separator")
                pos += 1
                expect = True
            else:
                if text[pos] != "{":
                    raise ValueError("Expected object")
                try:
                    record, pos = decoder.raw_decode(text, pos)
                except json.JSONDecodeError:
                    if not more:
                        raise
                    break
                yield record
                expect = False
        if not more:
            if not end:
                raise ValueError("Truncated input")
            break


def rows(split):
    if split not in ("train", "dev"):
        raise ValueError("Use the public training and validation annotations only")
    path = HOME / "april7.zip"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise OSError("Unverified 2Wiki release")
    with (
        zipfile.ZipFile(path) as z,
        z.open(split + ".json") as raw,
        io.TextIOWrapper(raw, "utf8") as f,
    ):
        yield from stream(f)


def content_id(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


@dataclass(frozen=True)
class Problem:
    question: str
    titles: tuple
    sentences: tuple

    @property
    def qid(self):
        return content_id(self.question)


def separated(row):
    """Hash-order entire articles. No question type, id, answer, hop count or source order."""
    docs = sorted(row["context"], key=lambda w: (content_id(w[0]), content_id(" ".join(w[1]))))
    problem = Problem(row["question"], tuple(t for t, _ in docs), tuple(tuple(s) for _, s in docs))
    truth = frozenset((t, int(k)) for t, k in row["supporting_facts"])
    return problem, truth
