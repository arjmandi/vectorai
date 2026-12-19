"""Independent packing of a book prefix and a controlled change to evidence grading."""

from itertools import accumulate

from .wisteria import SEP, WIDTHS, make_prefix, normalize

NAMES = ("exact", "paper", "plain", "context", "both", "plain_piece", "both_piece", "period_edit")


def parts(chunks, ranking, encode, decode, widths=WIDTHS):
    """Use cached encodings on either side of each verified blank-line boundary."""
    order = list(dict.fromkeys(map(int, ranking)))
    if not order or not all(
        0 <= i < len(chunks) and chunks[i] and not chunks[i][0].isspace() for i in order
    ):
        raise ValueError("Check content boundary")
    words = [chunks[j] for j in order]
    start = 0
    before = []
    for width in widths:
        suffix = encode(words[start])
        while len(before) + len(suffix) < width and start + 1 < len(words):
            before.extend(encode(words[start] + SEP))
            start += 1
            suffix = encode(words[start])
        take = words[: start + 1]
        ends = [k - len(SEP) for k in accumulate(len(t) + len(SEP) for t in take)]
        yield make_prefix(SEP.join(take), ends, (before + suffix)[:width], decode)


def change(t):
    return t.replace(". ", ".")


def trial(gold, context):
    if not gold or not gold.strip():
        raise ValueError("No evidence")
    raw = gold.lstrip("# ")
    a = normalize(raw)
    b = normalize(change(raw))
    intact = normalize(context.text)
    altered = normalize(change(context.text))
    if not (a and b):
        raise ValueError("No content remains")
    return dict(
        exact=int(any(gold.lower() in v.lower() for v in context.pieces)),
        paper=int(b in intact),
        plain=int(a in intact),
        context=int(a in altered),
        both=int(b in altered),
        plain_piece=int(any(a in normalize(t) for t in context.pieces)),
        both_piece=int(any(b in normalize(change(t)) for t in context.pieces)),
        period_edit=int(a != b),
    )
