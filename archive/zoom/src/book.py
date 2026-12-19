"""A versioned passage index with a progressive overview and verifiable source locations."""

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import orjson

from .answer_form import FORMS, matches, requested
from .data import ROOT, key
from .focus import expand
from .index import pack
from .library import Reader, restore, serialize
from .progressive import compile_text, read

FORMAT = 1


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def encoder_version():
    """Fingerprint the shared passage encoder and packing implementation, not user data."""
    files = orjson.loads((ROOT / "sources.json").read_bytes())
    version = {name: r["sha256"] for name, r in files.items() if name.startswith("bge/")}
    for name in ["net.py", "index.py"]:
        version[name] = sha((ROOT / "src" / name).read_bytes())
    return sha(orjson.dumps(version, option=orjson.OPT_SORT_KEYS))


def paragraphs(text, words=150):
    """Split at empty lines and word boundaries while preserving all source characters."""
    if words < 1 or not text.strip():
        raise ValueError("Provide nonempty text and a positive passage size")
    # Use starts of nonempty text blocks, retaining all separators with the preceding block.
    cuts = [0]
    for sep in re.finditer(r"(?:\r?\n[ \t]*){2,}", text):
        stop = sep.end()
        if stop < len(text) and text[cuts[-1] : stop].strip():
            cuts.append(stop)
    cuts.append(len(text))
    parts = []
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        first = a
        for n, m in enumerate(re.finditer(r"\S+", text[a:b])):
            if n > 0 and n % words == 0:
                parts.append(text[first : a + m.start()])
                first = a + m.start()
        parts.append(text[first:b])
    if not all(s.strip() for s in parts) or "".join(parts) != text:
        raise ValueError("Invalid source partition")
    return parts


def _fingerprint(meta):
    return sha(orjson.dumps(meta, option=orjson.OPT_SORT_KEYS))


def _read_archive(path):
    with zipfile.ZipFile(path, "r") as f:
        header = orjson.loads(f.read("edition.json"))
        raw = f.read("index.vzm")
    version = header.pop("edition")
    if (
        version != _fingerprint(header)
        or header.get("format") != FORMAT
        or header["index"] != sha(raw)
    ):
        raise ValueError("Edition integrity check failed")
    return header, raw, version


def write(path, docs, title, enc, *, previous=None, version=None, writer="potential", model=None):
    """The resulting file is immutable. Write a new file to update an edition."""
    if not docs or not all(isinstance(s, str) and s.strip() for s in docs):
        raise ValueError("Expected text passages")
    path = Path(path)
    if path.exists():
        raise FileExistsError("Choose a new edition path")
    revision = version if version is not None else encoder_version()
    known = {}
    if previous:
        older, raw, _ = _read_archive(previous)
        if older["encoder"] == revision:
            with np.load(io.BytesIO(raw), allow_pickle=False) as index:
                old = index["codes"]
            known = dict(zip(older["pages"], old, strict=True))
    hashes = [key(s) for s in docs]
    changed = {code: doc for code, doc in zip(hashes, docs, strict=True) if code not in known}
    count = sum(code in known for code in hashes)
    if changed:
        x = pack(enc.embed(list(changed.values()), batch=16))
        known.update(dict(zip(changed, x, strict=True)))
    codes = np.stack([known[h] for h in hashes])
    # Lexical statistics depend on the entire collection. The global plan may change
    # after even a single edit, so both always get recomputed.
    stream = io.BytesIO()
    serialize(docs, None, stream, codes=codes)
    raw = stream.getvalue()
    state = compile_text("".join(docs), title, model, writer)
    state.pop("text")
    header = dict(format=FORMAT, encoder=revision, pages=hashes, index=sha(raw), overview=state)
    header["edition"] = _fingerprint(header)
    with zipfile.ZipFile(path, "x") as archive:
        archive.writestr("edition.json", orjson.dumps(header), compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("index.vzm", raw)
    return dict(
        edition=header["edition"],
        digest=state["digest"],
        passages=len(docs),
        encoded=len(changed),
        reused=count,
        bytes=path.stat().st_size,
        rounds=state["rounds"],
    )


class Edition:
    def __init__(self, path):
        self.header, self.raw, self.id = _read_archive(path)
        self.overview = self.header["overview"]
        self.pages = restore(io.BytesIO(self.raw))[0]
        self._text = None
        self._reader = None
        if len(self.pages.pages) != len(self.header["pages"]):
            raise ValueError("Passage count mismatch")

    def page(self, j):
        if not 0 <= j < len(self.header["pages"]):
            raise IndexError("Passage not in this edition")
        s = self.pages[j]
        if key(s) != self.header["pages"][j]:
            raise ValueError("Passage checksum mismatch")
        return s

    def text(self):
        if self._text is None:
            s = "".join(self.page(i) for i in range(len(self.header["pages"])))
            if key(s) != self.overview["digest"]:
                raise ValueError("Text checksum mismatch")
            self._text = s
        return self._text

    def zoom(self, level=0, mode="certified", mesh=9, at=None):
        output = read(dict(**self.overview, text=self.text()), level, mode, mesh, at)
        return dict(edition=self.id, **output)

    def verify(self, citation):
        """Check source identity and precise quotation. No entailment or authenticity claim."""
        try:
            if citation["edition"] != self.id:
                return False
            j, a, b = [citation[t] for t in ["passage", "start", "end"]]
            if any(type(v) is not int for v in (j, a, b)):
                return False
            source = self.page(j)
            return (
                0 <= a < b <= len(source)
                and citation["digest"] == self.header["pages"][j]
                and citation["quote"] == source[a:b]
            )
        except (IndexError, KeyError, TypeError):
            return False

    def focus(self, citation, level=1):
        """Expand the same verified quotation without search or another model call."""
        if not self.verify(citation):
            raise ValueError("The quotation does not match this edition")
        if level not in (0, 1, 2, 3):
            raise ValueError("Invalid focus level")
        j = citation["passage"]
        a, b = citation["start"], citation["end"]
        source = self.page(j)
        if level == 0:
            x, y = a, b
        elif level == 1:
            x, y = expand(source, a, b)
        elif level == 2:
            x, y = 0, len(source)
        else:
            offset = sum(len(self.page(i)) for i in range(j))
            a += offset
            b += offset
            source = self.text()
            x, y = 0, len(source)
        text = source[x:y]
        if text[a - x : b - x] != citation["quote"]:
            raise ValueError("Quotation boundary lost")
        return dict(text=text, highlight=[a - x, b - x], citation=citation, level=level)

    def attach(self, enc=None, span=None, version=None):
        revision = version if version is not None else encoder_version()
        if self.header["encoder"] != revision:
            raise ValueError("Shared encoder changed. Rebuild the index in a new edition.")
        self._reader = Reader(io.BytesIO(self.raw), enc, span)

    def ask(self, questions, policy="balanced", minimum_score=None, expect="auto"):
        if self._reader is None:
            self.attach()
        rows = []
        for q, a in zip(
            questions,
            self._reader.read(questions, policy, minimum_score=minimum_score),
            strict=True,
        ):
            form = requested(q, expect)
            reason = (
                "below_threshold" if a.abstained else ("missing_span" if not a.answer else None)
            )
            if reason is None and not matches(a.answer, form):
                reason = "wrong_answer_form"
            cite = None
            if reason is None:
                cite = dict(
                    edition=self.id,
                    passage=a.passage,
                    digest=self.header["pages"][a.passage],
                    start=a.start,
                    end=a.end,
                    quote=a.answer,
                )
                if not self.verify(cite):
                    raise ValueError("Returned interval failed source check")
            rows.append(
                dict(
                    answer=a.answer if cite is not None else "",
                    abstained=cite is None,
                    expected=form,
                    reason=reason,
                    citation=cite,
                    evidence=a.evidence,
                    passage=a.passage,
                    reads=a.reads,
                    candidate_rank=a.chosen_rank,
                    bound_gap=a.upper_gap,
                    score=a.answer_score,
                )
            )
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("write")
    b.add_argument("source", type=Path)
    b.add_argument("book", type=Path)
    b.add_argument("--title", default="")
    b.add_argument("--previous", type=Path)
    b.add_argument("--words", type=int, default=150)
    b.add_argument("--writer", choices=["potential", "joint", "outline"], default="potential")
    z = sub.add_parser("zoom")
    z.add_argument("book", type=Path)
    z.add_argument("--level", type=int, choices=[0, 1, 2, 3], default=0)
    z.add_argument(
        "--mode",
        choices=["direct", "certified", "reference", "samples", "learned", "fold", "history"],
        default="certified",
    )
    z.add_argument("--mesh", type=int, default=9)
    z.add_argument("--at", type=float)
    z.add_argument("--json", action="store_true")
    a = sub.add_parser("ask")
    a.add_argument("book", type=Path)
    a.add_argument("questions", nargs="+")
    a.add_argument("--policy", default="balanced")
    a.add_argument("--minimum-score", type=float)
    a.add_argument("--expect", choices=FORMS, default="auto")
    a.add_argument("--citations", type=Path)
    v = sub.add_parser("check")
    v.add_argument("book", type=Path)
    v.add_argument("citations", type=Path)
    focus = sub.add_parser("focus")
    focus.add_argument("book", type=Path)
    focus.add_argument("citations", type=Path)
    focus.add_argument("--index", type=int, default=0)
    focus.add_argument("--level", type=int, choices=[0, 1, 2, 3], default=1)
    opt = parser.parse_args()
    if opt.command == "write":
        from .net import Net

        source = opt.source.read_bytes().decode("utf-8")
        out = write(
            opt.book,
            paragraphs(source, opt.words),
            opt.title,
            Net("bge"),
            previous=opt.previous,
            writer=opt.writer,
        )
    elif opt.command == "ask":
        out = Edition(opt.book).ask(opt.questions, opt.policy, opt.minimum_score, opt.expect)
        if opt.citations:
            with opt.citations.open("x", encoding="utf-8") as f:
                json.dump([t["citation"] for t in out], f, ensure_ascii=False, indent=2)
    elif opt.command == "focus":
        doc = Edition(opt.book)
        reports = orjson.loads(opt.citations.read_bytes())
        if opt.index < 0 or opt.index >= len(reports):
            raise ValueError("Quotation index out of bounds")
        out = doc.focus(reports[opt.index], opt.level)
    elif opt.command == "check":
        doc = Edition(opt.book)
        reports = orjson.loads(opt.citations.read_bytes())
        out = [doc.verify(cite) for cite in reports]
        if not out or not all(out):
            print(json.dumps(out))
            raise SystemExit(1)
    else:
        out = Edition(opt.book).zoom(opt.level, opt.mode, opt.mesh, opt.at)
        if not opt.json:
            import sys

            sys.stdout.buffer.write(out["text"].encode())
            return
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
