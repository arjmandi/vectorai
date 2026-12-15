"""Conditional evidence features for articles in a proposed explanation."""

import re
from functools import lru_cache

import numpy as np

from .two_titles import STOP, ratio

YEAR = re.compile(r"(?<!\d)[12]\d{3}(?!\d)")
DIGITS = re.compile(r"\d+")
NUMBER = re.compile(r"(^| )[0-9]+ ")
CAPITAL = re.compile(r"(?:\b[A-Z][^\s,.]+\s*)+")
MONTH = re.compile(r" jan| feb| mar(?:ch| )| apr| may | jun| jul| aug| sep| oct| nov| dec")
LOC = re.compile(r"\b(?:at|to|in|from|of|on|outside)\s+(?:the )?[A-Z]")
MARKERS = (
    " born ",
    " birth",
    " native ",
    " died",
    " death",
    " died in ",
    " buried",
    " passed away",
    " born in ",
    " born on ",
    " died on ",
    " raised",
    " grew up",
    " city ",
    " town ",
    " located",
    " school ",
    " area ",
    " country",
    " village",
    " district",
    " married",
    " spouse",
    " husband",
    " wife ",
    " mother",
    " father",
    " child",
    " son ",
    " daughter",
    " family",
    " parent",
    " grandfather",
    " grandmother",
    " brother",
    " sister",
    " aunt",
    " uncle",
    " elder",
    " younger",
    " cousin",
    " paternal",
    " maternal",
    " director",
    " directed",
    " by ",
    " film",
    " series ",
    " producer",
    " produced ",
    " screenplay",
    " plays ",
    " actor",
    " cast ",
    " written",
    " author",
    " published",
    " writer",
    " based on ",
    " composed",
    " composer",
    " singer",
    " song",
    " released",
    " recorded",
    " performed",
    " lyrics",
    " nationality",
    " citizen",
    " politician",
    " player",
    " served ",
    " musician",
    " competed",
    " was a",
    " is a",
    " is an ",
    " was an ",
    " american ",
    " british ",
    " former ",
    " band ",
    " musical",
    " name ",
    " lived",
    " life ",
    " origin",
    " until ",
    " founded",
    " became",
    " known ",
    " University".lower(),
)


@lru_cache(maxsize=45000)
def local(text, source):
    words = source.split()
    vocab = frozenset(words)
    detail = vocab - STOP
    years = YEAR.findall(source)
    numbers = DIGITS.findall(source)
    marker = [int(k in source) for k in MARKERS]
    tokens = (
        len(words),
        len(text),
        len(vocab),
        len(detail),
        len(years),
        len(numbers),
        len(MONTH.findall(source)),
        len(LOC.findall(text)),
        len(CAPITAL.findall(text)),
        sum(x.isupper() for x in text),
        text.count(","),
        text.count("("),
        text.count(")"),
        text.count("-"),
        text.count("–"),
        text.count("—"),
        text.count('"'),
        text.count(";"),
        text.find("("),
        text.find(")"),
        int(any(1500 < int(y) < 2026 for y in years)),
        int(bool(YEAR.search(text.split(")", 1)[0]))),
        int(bool(NUMBER.match(source))),
        *(int(source.startswith(k)) for k in [" he ", " she ", " it ", " in ", " the ", " on "]),
    )
    return vocab, detail, source.replace(" ", ""), (*tokens, *marker)


def content(rel, i, picked):
    names = rel.labels
    q = rel.query
    doc = rel.body[i]
    other = [j for j in picked if j != i]
    if not other:
        raise ValueError("This reader expects at least two articles")
    # A proposed explanation is an input to the local decision, not an observed answer.
    title = names[i]
    n = len(doc.sentences)
    fixed = [
        len(picked),
        rel.explicit.sum(),
        rel.explicit[i],
        rel.anchor_score[i],
        rel.incoming[i],
        rel.anchor[i, 1],
        rel.anchor[i, 2],
        rel.anchor[i, 5],
        rel.anchor[i, 8],
        len(q.labels),
        len(q.rich),
        n,
        len(doc.text),
        len(title.key),
        title.counts,
        title.main != title.full,
        max(rel.adjacency[i, j] for j in other),
        max(rel.adjacency[j, i] for j in other),
        *rel.cues,
    ]
    outputs = []
    for j, (text, s) in enumerate(zip(rel.sentences[i], doc.sentences, strict=True)):
        vocab, detail, dense, stats = local(text, s)
        mention = []
        for k in other:
            y = names[k]
            mention.append(
                [
                    y.full in s,
                    y.main in s,
                    bool(y.alias) and y.alias in dense,
                    bool(y.key) and y.key in dense,
                    ratio(y.words, vocab),
                    ratio(y.chosen, detail),
                    y.head in vocab,
                    y.last in vocab,
                    len(y.words & vocab),
                    len(detail & rel.body[k].rich),
                    rel.explicit[k] and (y.main in s),
                    not rel.explicit[k] and (y.main in s),
                ]
            )
        outputs.append(
            [
                j,
                n - 1 - j,
                j / max(n - 1, 1),
                len(s) / max(len(doc.text), 1),
                title.main in s,
                title.alias in dense,
                title.head in vocab,
                title.last in vocab,
                len(vocab & q.labels),
                len(detail & q.rich),
                ratio(q.rich, detail),
                ratio(q.labels, vocab),
                len(detail - title.chosen),
                len((detail & q.rich) - title.chosen),
                len(detail - q.rich),
                len(detail - title.chosen - q.rich),
                *(max(t) for t in zip(*mention, strict=True)),
                *stats,
                *fixed,
            ]
        )
    if not outputs:
        raise ValueError("Empty article")
    a = np.asarray(outputs, "f")
    signal = a[:, [8, 9, 13, 16, 17, 18, 20, 21, 24, 25, 26, 27, 32, 34, 35]]
    # Let the classifier tell a unique reference from one that appears everywhere.
    context = np.broadcast_to(np.hstack((signal.max(0), signal.sum(0))), (n, 2 * signal.shape[1]))
    return np.hstack((a, signal - signal.max(0), context))


def conditional(net, chosen):
    chosen = tuple(sorted(chosen))
    addresses = []
    rows = []
    for i in chosen:
        data = content(net, i, chosen)
        rows.append(data)
        addresses.extend((net.names[i], j) for j in range(len(data)))
    return np.concatenate(rows), addresses


def replies(addresses, logits, spare=0.0, minimum=True):
    """Choose positive log-odds and guarantee a best sentence per selected title."""
    use = set()
    best = {}
    if len(addresses) != len(logits):
        raise ValueError("Bad conditional scores")
    for addr, v in zip(addresses, logits, strict=True):
        t, _ = addr
        if t not in best or v > best[t][0]:
            best[t] = (v, addr)
        if v > spare:
            use.add(addr)
    if minimum:
        use.update(a for _, a in best.values())
    return frozenset(use)


def metric(prediction, truth):
    # Match the authors' v1.1 support evaluation, including order of deduplication.
    got = [(t.lower(), j) for t, j in set(prediction)]
    ref = [(t.lower(), j) for t, j in set(truth)]
    tp = sum(a in ref for a in got)
    fp = len(got) - tp
    fn = sum(a not in got for a in ref)
    precision = tp / len(got) if got else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    score = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return int(fp + fn == 0), score, precision, recall
