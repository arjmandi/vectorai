"""Frozen external-model inputs and human-readable audit receipts."""

import csv
import hashlib
import io
import json
from dataclasses import dataclass

import numpy as np

from .scope_pair import OUT, ROOT, check, sha

HOME = ROOT / "tmp" / "xprovence"
M = HOME / "model"
INPUT = HOME / "inputs"
SLUG = "naver/xprovence-reranker-bgem3-v2"
REV = "f2798d357213c40164bdd79557d6d2e43ca7d8d2"
FILE = "model.safetensors"
PINS = {
    "config.json": (807, "dff29375d7d58e3b83aceab9254860846013fee4f851c884f743d4258f3194e9"),
    "tokenizer.json": (
        17083151,
        "5d704acb9b49c8315d60393b34ec989aa0d6c2e3e0682f6b5cf6ab79649ca685",
    ),
    "sentencepiece.bpe.model": (
        5069051,
        "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    ),
    "tokenizer_config.json": (
        1392,
        "52f012ba0703c1da824a5b2bec660940babaf9bd9943a1249837850bec878023",
    ),
    "special_tokens_map.json": (
        964,
        "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
    ),
    "modeling_xprovence_hf.py": (
        21091,
        "e4a51681e106dffe7d06243ed2b9c5f1fb44ce21f02de7cee5b4b5b36996c986",
    ),
    "README.md": (9724, "b5483a6b5050d84c8c03b688dfefbcef164248e3960fd6e37fcc94d4065f94ce"),
    FILE: (2271080220, "be4ca7a7ac5a426b5dfec1c949dfbf7f3324ce38a95a95e2ac517f6234860e09"),
}
LANG = "xx_sent_ud_sm-3.8.0-py3-none-any.whl"
WHEEL = (4324421, "1b5fb9321723b395f76458d2a13b7a3673c537eb58c0a9df3778f4e0950180b4")
SOURCE = "https://github.com/explosion/spacy-models/releases/download/xx_sent_ud_sm-3.8.0/"
SIZES = dict(books_dev=480, books_test=1800, scope_dev=1110, scope_test=7240)
PARTS = tuple(SIZES)
SETTINGS = ("XPROVENCE-PLAN", "XPROVENCE-WORDS-PLAN", "XPROVENCE-CHECK-PLAN")


def check_asset(path, spec):
    check(path.stat().st_size == spec[0] and sha(path) == spec[1], path)


def read(tag):
    with (OUT / f"xp_{tag}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(tag, rows, mode):
    check(mode in ("export", "verify", "replay") and rows)
    check(all(list(t) == list(rows[0]) for t in rows))
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p = OUT / f"xp_{tag}.csv"
    if mode == "export" and not p.exists():
        with p.open("xb") as f:
            f.write(buf.getvalue().encode())
    if mode == "replay":
        for i, (before, after) in enumerate(
            zip(read(tag), csv.DictReader(io.StringIO(buf.getvalue())), strict=True)
        ):
            check(list(before) == list(after))
            for k, x in before.items():
                y = after[k]
                if x != y:
                    check(not (x.lstrip("-").isdigit() and y.lstrip("-").isdigit()), tag, k, i)
                    check(np.isclose(float(x), float(y), atol=2.0e-8, rtol=3.0e-9), tag, k, i)
    else:
        check(p.read_bytes() == buf.getvalue().encode(), p)


def key(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_local(name, data, mode):
    check(mode in ("export", "verify"))
    buf = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    if mode == "export" and not name.exists():
        with name.open("xb") as f:
            f.write(buf)
    check(buf == name.read_bytes())


@dataclass(frozen=True)
class Request:
    question: str
    texts: tuple
    addresses: tuple
    book: int

    def __post_init__(self):
        check(self.question.strip() and all(t.strip() for t in self.texts))
        check(
            (
                self.book >= 0
                and len(self.texts) == len(self.addresses) == 5
                and len(set(self.addresses)) == 5
            )
            or (self.book < 0 and len(self.texts) == 1 and self.addresses == (0,))
        )


def fingerprint(items):
    return key(
        json.dumps(
            [(r.book, r.question, r.addresses, list(map(key, r.texts))) for r in items],
            separators=(",", ":"),
        )
    )


def tokenizer():
    from tokenizers import Tokenizer

    check_asset(M / "tokenizer.json", PINS["tokenizer.json"])
    t = Tokenizer.from_file(str(M / "tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    check([t.token_to_id(z) for z in ("<s>", "<pad>", "</s>", "<unk>")] == [0, 1, 2, 3])
    return t
