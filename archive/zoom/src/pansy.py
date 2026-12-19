"""Features available before a single paid inference. Strings never enter released tables."""

import hashlib
import re
import string
from collections import Counter

import numpy as np

from .data import CACHE
from .guten import check
from .mango import DECODERS, MODES
from .mango_replay import offers
from .papaya_order import prob
from .quince import NAMES
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "pansy"
STAGES = ("tune", "check")
TYPES = (
    "what",
    "which",
    "where",
    "when",
    "who",
    "whose",
    "how",
    "why",
    "name",
    "year",
    "many",
    "much",
    "long",
)
MONTHS = frozenset(
    "january february march april may june july august september october november december".split()
)
COPULA = frozenset("was is were are of by in on at for to with".split())
PRODUCT = DECODERS.index("product")
SLOTS = tuple(
    DECODERS.index(name) for name in ("maple", "sumac", "product", "best_product", "locator")
)
INPUTS = ("scores", "language", "both")
PROFILES = ("local", "all")
KINDS = ("plain", "prior", "boost")
FOLDS = 6
SEED = 87501


def tag(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        t = np.ascontiguousarray(x)
        h.update(f"{t.dtype.str} {t.shape} ".encode())
        h.update(memoryview(t).cast("B"))
    return h.hexdigest()


def language(q, doc, left, right, tokens):
    check(0 <= left < right <= len(doc) and len(q) > 0)
    answer = doc[left:right]
    term = tokens(answer)
    raw = answer.split()
    query = tokens(q)
    qset = set(query)
    values = Counter(term)
    n = max(1, len(term))
    length = max(1, len(answer))
    before = tokens(doc[max(left - 96, 0) : left])
    after = tokens(doc[right : right + 96])
    prev = doc[left - 1 : left] if left else ""
    following = doc[right : right + 1]
    numeric = sum(c.isdigit() for c in answer)
    caps = sum(c.isupper() for c in answer)
    mixed = sum(c in string.punctuation for c in answer)
    present = len(set(term) & qset)
    score = [
        len(q),
        len(query),
        len(qset),
        len(raw),
        len(term),
        len(values),
        length,
        present,
        present / n,
        sum(t in qset for t in term) / n,
        len(values) / n,
        int(not term),
        len(doc),
        left / len(doc),
        right / len(doc),
        doc.count(answer),
        doc.casefold().count(answer.casefold()),
        int(answer.casefold() in q.casefold()),
        bool(answer[0].isupper()),
        bool(answer[0].isdigit()),
        caps,
        caps / length,
        numeric,
        numeric / length,
        mixed,
        mixed / length,
        int(any(t in MONTHS for t in term)),
        any(re.fullmatch(r"[12][0-9]{3}", t) for t in term),
        int("%" in answer),
        int("-" in answer),
        int("," in answer),
        int("." in answer),
        int(not prev or prev.isspace()),
        int(not following or following.isspace()),
        int(bool(prev) and prev.isalnum()),
        int(bool(following) and following.isalnum()),
        bool(before and before[-1] in COPULA),
        bool(after and after[0] in COPULA),
        len(set(before) & qset),
        len(set(after) & qset),
        len(set(before[-5:]) & qset),
        len(set(after[:5]) & qset),
        sum(t in COPULA for t in term),
        sum(t in qset for t in before[-3:] + after[:3]),
        *(word in qset for word in TYPES),
    ]
    return np.asarray(score, "d")


def features(d, q, aux, questions, docs, tokens):
    n = len(questions)
    check(len(d["ids"]) == n)
    ix = np.arange(n)
    base = prob(q["source"][NAMES.index("blend_75")])
    chosen = base.argmax(1)
    check(np.array_equal(chosen, aux["chosen"]))
    pos = offers(d, docs)
    rows = []
    for m in range(len(MODES)):
        coordinates = pos[m, ix, chosen, PRODUCT]
        language_rows = []
        for i, (lft, rgt) in enumerate(coordinates):
            doc = docs[d["ids"][i, chosen[i]]]
            language_rows.append(language(questions[i], doc, int(lft), int(rgt), tokens))
        a = d["choices"][m, ix, chosen]
        estimate = a[:, PRODUCT]
        source = aux["forecast"]
        rank = np.argsort(aux["order"], axis=1)[ix, chosen]
        cols = [
            aux["risks"][m].T,
            aux["disagree"][m].T,
            d["prior"][ix, chosen],
            d["prior"][:, 0],
            d["locator"][ix, chosen, 2:],
            chosen,
            rank,
            d["question"],
            d["lengths"][ix, chosen],
            estimate[:, 1] - estimate[:, 0],
            estimate[:, 0] / d["lengths"][ix, chosen],
            a[:, SLOTS, 2:].reshape(n, -1),
        ]
        for stream in (base, *source, d["scores"][m].astype("d")):
            s = np.sort(stream, axis=1)
            cols.extend(
                [
                    stream[ix, chosen],
                    stream.sum(1),
                    s[:, -1],
                    s[:, -2],
                    s[:, -1] - s[:, -2],
                    stream[ix, chosen] - s[:, -1],
                    (stream**2).sum(1),
                ]
            )
        rows.append((np.column_stack(cols), np.array(language_rows), coordinates))
    scores, words, starts = map(np.stack, zip(*rows, strict=True))
    out = dict(
        scores=scores,
        language=words,
        location=starts,
        chosen=chosen,
        raw=1 - aux["empty_risk"],
        valid=1 - aux["risks"][:, 0],
        ids=d["ids"][ix, chosen],
    )
    check(scores.shape[:2] == words.shape[:2] == (len(MODES), n))
    check(all(np.isfinite(t).all() for t in out.values()))
    check(np.all(np.abs(out["raw"] - d["choices"][:, ix, chosen, PRODUCT, 5:7].min(2)) < 1e-14))
    return out


def subsets(d, q, aux, ix):
    dd = {k: d[k][ix] for k in ("ids", "prior", "locator", "question", "lengths")}
    dd.update({k: d[k][:, ix] for k in ("choices", "scores")})
    dd.update({k: d[k] for k in ("span", "dp")})
    qq = {"source": q["source"][:, ix]}
    zz = {k: aux[k][ix] for k in ("order", "chosen")}
    zz.update({k: aux[k][:, ix] for k in ("forecast", "empty_risk")})
    zz.update({k: aux[k][:, :, ix] for k in ("risks", "disagree")})
    return dd, qq, zz


def path(stage, kind):
    check(stage in STAGES and kind in ("input", "prediction", "opening"))
    return HOME / (stage + "-" + kind + ".npz")


def reopen(stage, kind):
    f = path(stage, kind)
    check_seals(f"PANSY-{stage.upper()}-{kind.upper()}")
    info = table(f"pansy_{stage}_{kind}")
    check({t["sha"] for t in info} == {digest(f)})
    with np.load(f) as z:
        return dict(z)
