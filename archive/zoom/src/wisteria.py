"""Expose the same ranked source at six token budgets. No reader or answer cache."""

import re
import string
from dataclasses import dataclass
from itertools import accumulate

WIDTHS = (128, 256, 512, 1024, 2048, 4096)
METHODS = ("bm25", "dense", "field", "without", "fusion", "modern", "cheap", "all")
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
SEP = "\n\n"
ART = re.compile(r"\b(?:a|an|the)\b")
DROP = str.maketrans("", "", string.punctuation)


def normalize(text):
    """The English HiChunk equivalence, including punctuation deletion before articles."""
    return " ".join(ART.sub(" ", text.lower().translate(DROP)).split())


@dataclass(frozen=True)
class Prefix:
    text: str
    pieces: tuple[str, ...]
    tokens: int
    cut: bool

    def extension(self, smaller):
        if smaller is None:
            return True
        return self.text.startswith(smaller.text)


def make_prefix(raw, ends, tokens, decode):
    """Never credit an artificial replacement character or the join as source text."""
    got = decode(tokens)
    literal = got
    if not raw.startswith(got):
        literal = got.rstrip("\ufffd")
        if (
            literal == got
            or not raw.startswith(literal)
            or got.count("\ufffd") - literal.count("\ufffd") > 3
        ):
            raise ValueError("Token decoder changed the source")
    size = len(literal)
    parts = []
    a = 0
    for end in ends:
        if a >= size:
            break
        parts.append(raw[a : min(end, size)])
        a = end + len(SEP)
    return Prefix(got, tuple(parts), len(tokens), literal != got)


def ordered(chunks, ids):
    picked = []
    for i in dict.fromkeys(map(int, ids)):
        if not 0 <= i < len(chunks) or not chunks[i]:
            raise ValueError("Invalid source position")
        picked.append(chunks[i])
    return picked


def contexts(picked, encode, decode, widths=WIDTHS):
    """Produce all distinct stopping prefixes in one forward scan.

    Tokenization is of the complete joined string at each addition. Consequently
    a boundary-sensitive tokenizer need not make concatenation associative.
    """
    if not widths or min(widths) < 1 or tuple(sorted(set(widths))) != tuple(widths):
        raise ValueError("Widths must increase")
    ids = []
    raw = ""
    ends = []
    pos = 0
    for width in widths:
        while len(ids) < width and pos < len(picked):
            raw += (SEP if pos else "") + picked[pos]
            ends.append(len(raw))
            ids = encode(raw)
            pos += 1
        yield make_prefix(raw, ends, ids[:width], decode)


def direct(picked, encode, decode, width):
    """Independent pack for one budget. Rebuild and re-encode at every boundary."""
    parts = []
    for piece in picked:
        if len(encode(SEP.join(parts))) >= width:
            break
        parts.append(piece)
    text = SEP.join(parts)
    ends = [x - len(SEP) for x in accumulate(len(t) + len(SEP) for t in parts)]
    return make_prefix(text, ends, encode(text)[:width], decode)


def reference(quote):
    if not quote or not quote.strip():
        return "", "", False
    return quote.lower(), normalize(quote.lstrip("# ").replace(". ", ".")), True


def measure(ref, context, previous=None):
    """The official normalized test and a stricter, within-piece source test."""
    exact, query, exists = ref
    hit = int(exists and query in normalize(context.text))
    piece = int(bool(query) and any(query in normalize(x) for x in context.pieces))
    strict = int(bool(exact) and any(exact in x.lower() for x in context.pieces))
    return dict(
        tokens=context.tokens,
        pieces=len(context.pieces),
        cut=int(context.cut),
        unstable=int(not context.extension(previous)),
        hit=hit,
        piece=piece,
        strict=strict,
        flat_only=hit * (1 - piece),
        piece_only=piece * (1 - hit),
        normalized_only=hit * (1 - strict),
        exact_only=strict * (1 - hit),
    )
