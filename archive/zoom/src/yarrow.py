"""Audit the words behind a hit. Relaxed checks never change the official score."""

import re
from bisect import bisect_left, bisect_right
from unicodedata import category, normalize

import numpy as np

from .guten import WORD, check

K = (1, 2, 3, 5, 10, 20)
RULES = ("raw", "spaces", "type", "tokens", "plain")
LABELS = (*RULES, "across", "unmatched", "empty")
SCALES = ("hit", "dcg", "address", "words")
SIGNS = str.maketrans(
    {**dict.fromkeys("‘’‚‛ʼ", "'"), **dict.fromkeys("“”„‟", '"'), **dict.fromkeys("‐‑‒–—―−", "-")}
)
LEX = re.compile(r"[^\W_]+")
NEG = re.compile(
    r"(?:\b(?:no|nor|not|never|neither|cannot|without|nothing|nobody|none|nowhere|hardly)\b|n['’]t\b)"
)


def variants(raw):
    lower = raw.lower()
    spaces = " ".join(lower.split())
    typ = normalize("NFC", spaces).translate(SIGNS)
    plain = "".join(c for c in normalize("NFD", typ) if category(c) != "Mn")
    return lower, spaces, typ, LEX.findall(typ), LEX.findall(plain)


def edit(pattern, source):
    """Minimum unit edit cost against any substring. No charge for either outside flank."""
    m = len(pattern)
    if not m:
        return 0
    masks = {}
    for j, ch in enumerate(pattern):
        masks[ch] = masks.get(ch, 0) | 1 << j
    head = 1 << (m - 1)
    best = score = m
    pos, neg = -1, 0
    for ch in source:
        eq = masks.get(ch, 0)
        vert = eq | neg
        horiz = (((eq & pos) + pos) ^ pos) | eq
        up, down = neg | ~(horiz | pos), horiz & pos
        score += bool(up & head) - bool(down & head)
        best = min(score, best)
        if not best:
            return 0
        # The zero at the low bit (as opposed to a unit boundary insertion)
        # gives the first row zero cost, so a new substring may start anywhere.
        up <<= 1
        pos, neg = (down << 1) | ~(vert | up), up & vert
    return best


def minimum_words(t, phrase):
    """Whole whitespace words needed to cover the best occurrence, preserving edge spaces."""
    if not phrase or phrase not in t:
        return 0
    starts, ends = [], []
    for m in WORD.finditer(t):
        starts.append(m.start())
        ends.append(m.end())
    best = 0
    i = t.index(phrase)
    while i >= 0:
        lft = bisect_right(starts, i) - 1
        right = bisect_left(ends, i + len(phrase))
        if lft >= 0 and right < len(ends):
            check(phrase in t[starts[lft] : ends[right]])
            n = right - lft + 1
            if not best or n < best:
                best = n
        i = t.find(phrase, i + 1)
    return best


def surround(t):
    return " " + " ".join(t) + " " if t else ""


def prepare(chunks):
    cols = list(zip(*(variants(x) for x in chunks), strict=True))
    search = (*cols[:3], *(tuple(map(surround, c)) for c in cols[3:]))
    across = surround(w for row in cols[4] for w in row)
    return search, cols[3], across


def inventory(index, phrase, original):
    search, tokens, across = index
    check(0 <= original < len(tokens))
    a, b, c, d, e = variants(phrase)
    tests = (a, b, c, surround(d), surround(e))
    found = [
        [i for i, s in enumerate(row) if q and q in s] for row, q in zip(search, tests, strict=True)
    ]
    raw = found[0]
    n = [minimum_words(search[0][j], a) for j in raw]
    dist = edit(d, tokens[original])
    check((bool(d) and dist == 0) == (original in found[3]))
    guard = NEG.search(a) is not None
    return raw, dict(
        counts=[len(x) for x in found],
        at=[original in x for x in found],
        cross=bool(tests[-1] and tests[-1] in across),
        length=len(a.split()),
        minimum=min((x for x in n if x), default=0),
        distance=dist,
        units=len(d),
        cue=guard,
        missing=guard and not NEG.search(search[0][original]),
    )


def measure(chunks, targets, original, ranks):
    n, m, d = ranks.shape
    check(len(chunks) >= d == max(K) and len(targets) == n == len(original) > 0)
    check(ranks.dtype.kind in "iu" and ranks.min() >= 0 and ranks.max() < len(chunks))
    check((np.diff(np.sort(ranks, axis=2), axis=2) > 0).all())
    index = prepare(chunks)
    truth = np.zeros((n, len(chunks)), bool)
    rows = []
    for i, (t, o) in enumerate(zip(targets, original, strict=True)):
        where, audit = inventory(index, t, o)
        truth[i, where] = True
        rows.append(audit)
    rank = np.arange(1, d + 1)
    first = np.where(np.take_along_axis(truth[:, None, :], ranks, axis=2), rank, d + 1).min(-1)
    addr = np.where(ranks == np.asarray(original)[:, None, None], rank, d + 1).min(-1)
    sizes = np.array([len(c.split()) for c in chunks])
    check(sizes.min() > 0)
    words = sizes[ranks].cumsum(-1)[..., np.asarray(K) - 1]
    result = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    return dict(**result, first=first, addr=addr, words=words)


def classes(data, local=False):
    """First matching rule at the original address or anywhere in a single passage."""
    cols = data["at"] if local else data["counts"] > 0
    x = np.where(cols, np.arange(len(RULES)), len(LABELS) - 2).min(-1)
    if not local:
        x = np.where(data["cross"] & (x > 4), 5, x)
    return np.where(data["length"] > 0, x, len(LABELS) - 1)


def scores(first, addr, words):
    ok = first[..., None] <= K
    hit = addr[..., None] <= K
    check(ok.shape == hit.shape == words.shape)
    return np.stack([ok, ok / np.log2(1 + first[..., None]), hit, words], axis=-1)
