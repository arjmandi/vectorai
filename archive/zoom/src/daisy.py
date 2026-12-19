"""Independent Qwen letter prompts for precisely the same visible passages as BLUEBELL."""

import numpy as np

from .folio_data import FOLDER
from .orchid import HASH
from .petal import check
from .tulip import ROOT, digest, literal_tokenizer, package

HOME = ROOT / "tmp" / "daisy"
LABELS = (32, 33, 34)
FRONT = (151644, 872, 198)
END = (151645, 198, 151644, 77091, 198)
INSTRUCTION = (
    "Use the passage to answer the question. Pay attention to who or what a negation applies to, conditions, and exceptions."
    " Choose C if the answer cannot be determined. Reply with just one letter.\n"
    "A. Yes\nB. No\nC. Don't know\n\nPassage\n"
)


def file(part, kind, number=None):
    prefix = part + "-" + kind
    return HOME / (prefix + ("" if number is None else "-" + str(number)) + ".npz")


def tokenizer():
    check(digest(FOLDER / "tokenizer.json") == HASH)
    t = literal_tokenizer(FOLDER / "tokenizer.json")
    check(
        all(
            t.encode(c, add_special_tokens=False).ids == [j]
            for c, j in zip("ABC", LABELS, strict=True)
        )
    )
    return t


def prompt(t, question, bits):
    check(question.strip())
    text = INSTRUCTION + bits + "\n\nQuestion\n" + question + "\n\nChoose A, B or C."
    plain = t.encode(text, add_special_tokens=False).ids
    check(plain and max(plain) < 151643 and len(plain) < 32760)
    return (*FRONT, *plain, *END)


def pack(t, items):
    from .bluebell import LEVELS, paths

    # Sorting by tokens only makes common causal histories adjacent. No group IDs.
    rows = []
    lookup = np.empty((len(items), len(LEVELS)), "i")
    n = np.empty_like(lookup)
    for i, x in enumerate(items):
        seen = {}
        for h, v in enumerate(paths(x)):
            if v.bits not in seen:
                seen[v.bits] = len(rows)
                rows.append(prompt(t, x.question, v.rendered()))
            lookup[i, h] = seen[v.bits]
            n[i, h] = v.count
    order = np.array(sorted(range(len(rows)), key=rows.__getitem__), "i")
    inverse = np.argsort(order).astype("i")
    use = inverse[lookup]
    data = package([rows[j] for j in order], lookup=use, words=n, order=order)
    check(np.array_equal(lookup, order[use]))
    check(np.array_equal(np.unique(use), np.arange(len(rows))))
    check((lookup[1:, 0] > lookup[:-1, -1]).all() and (np.diff(n, axis=1) >= 0).all())
    return data


def source(part, record):
    f = file(part, "input")
    check(record["part"] == part and digest(f) == record["sha"])
    with np.load(f) as z:
        d = dict(z)
    n, m = int(record["n"]), int(record["prompts"])
    check(d["lookup"].shape == d["words"].shape == (n, 4))
    check(len(d["ids"]) == int(record["logical_unique"]))
    check(d["ptr"][0] == 0 and d["ptr"][-1] == len(d["ids"]))
    check(np.array_equal(np.unique(d["lookup"]), np.arange(m)))
    check(np.array_equal(np.sort(d["order"]), np.arange(m)))
    check(np.all(np.diff(d["ptr"]) > 0))
    check(np.diff(d["ptr"])[d["lookup"]].sum() == int(record["logical_all"]))
    return d


def rows(d, a, b):
    check(0 <= a < b < len(d["ptr"]))
    edges = d["ptr"][a : b + 1]
    result = [d["ids"][u:v].tolist() for u, v in zip(edges, edges[1:], strict=False)]
    check(all(tuple(s[: len(FRONT)]) == FRONT and tuple(s[-len(END) :]) == END for s in result))
    return result
