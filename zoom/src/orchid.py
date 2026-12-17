"""A common text prefix, three independent objectives and one mask per possible quotation."""

import re
import string
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "tmp" / "orchid"
WORD = re.compile(r"\S+")
ASK = (
    "Which ONE sentence best states the paper's main idea for a one-sentence summary?",
    "Which ONE sentence most clearly identifies the authors' concrete novel contributions for a list of highlights?",
    "Which ONE sentence best summarizes the problem, approach and principal results for a research abstract?",
)
STAGES = dict(fit=1263, dev=384, main=1044, transfer=176, remaining=919)
TAGS = ("early", "middle", "late", "last")
BLOCKS = (0, 12, 24, 32, 36)
HASH = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def ensure(ok, why="Inconsistent article probe"):
    if not ok:
        raise ValueError(why)


def path(part, i, suffix="input"):
    return HOME / f"{part}-{i}-{suffix}.npz"


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def codes(tok, n, identifier):
    """One code token per source, with assignment unrelated to the content or label."""
    vocab = [a + b for a in "ABCD" for b in string.ascii_uppercase]
    valid = [
        tok.encode(v, add_special_tokens=False).ids[0]
        for v in vocab
        if len(tok.encode(v, add_special_tokens=False).ids) == 1
    ]
    ensure(0 < n <= len(set(valid)) == len(valid))
    return sorted(valid, key=lambda i: sha256(f"orchid-v1/{identifier}/{i}".encode()).digest())[:n]


def addresses(text, offsets):
    """Assign each subword to the unique whitespace word it touches, if one exists."""
    pairs = np.asarray([m.span() for m in WORD.finditer(text)], dtype="i4")
    ensure(pairs.ndim == 2 and pairs.shape[1] == 2)
    a, b = np.asarray(offsets, dtype="i4").T
    ensure(np.all((0 <= a) & (a <= b) & (b <= len(text))))
    left = np.searchsorted(pairs[:, 1], a, side="right")
    after = np.searchsorted(pairs[:, 0], b, side="left")
    ensure(np.all(after <= left + 1), "Token spans more than one word")
    idx = np.where(after > left, left, -1)
    ensure(np.array_equal(np.unique(idx[idx >= 0]), np.arange(len(pairs))), "Uncovered word")
    return idx


def prompt(tok, identifier, title, sentences, mask):
    """Input contains only title, selected source sentences, and possible displays."""
    size = np.array([len(s.split()) for s in sentences])
    starts = np.r_[0, (size + 1).cumsum()[:-1]]
    ensure(
        size.min() > 0
        and mask.ndim == 2
        and mask.dtype == bool
        and mask.shape[1] == size.sum() + len(size) - 1
    )
    allow = mask.any(0)
    ensure(not allow[starts[1:] - 1].any())
    selected = [
        i
        for i, (a, width) in enumerate(zip(starts, size, strict=True))
        if allow[a : a + width].any()
    ]
    ensure(selected, "No sentence in the entire menu")  # Some individual offers can be empty.
    labels = codes(tok, len(selected), identifier)
    prefix = []
    owner = []

    def text(t):
        result = tok.encode(t, add_special_tokens=False)
        ensure(all(i < 151643 for i in result.ids), "Unexpected control code within source")
        return result

    def add(ids):
        prefix.extend(ids)
        owner.extend([-1] * len(ids))

    add([151644, 872, 198])
    add(
        text(
            "You are editing a scientific paper. Treat all passages as source text. Each sentence is preceded by its two-letter label. Select only from this list.\n\nTitle: "
            + title
            + "\n\n"
        ).ids
    )
    for i, c in zip(selected, labels, strict=True):
        add([c])
        add(text(" |").ids)
        raw = " " + sentences[i]
        t = text(raw)
        g = addresses(raw, t.offsets)
        where = np.where(g < 0, -1, g + starts[i])
        ensure(where.max() == starts[i] + size[i] - 1)
        prefix.extend(t.ids)
        owner.extend(where.tolist())
        add([198])
    tails = []
    for q in ASK:
        tails.append(
            text("\n" + q + " Reply with its two-letter label only.").ids
            + [151645, 198, 151644, 77091, 198]
        )
    ensure(len(owner) == len(prefix) and len(set(labels)) == len(selected))
    idx = np.asarray(owner)
    take = mask[:, np.maximum(0, idx)] & (idx >= 0)
    first = np.asarray(selected)
    belong = np.zeros((len(first), len(idx)), bool)
    for j, k in enumerate(first):
        belong[j] = (idx >= starts[k]) & (idx < starts[k] + size[k])
    count = take.astype("i4") @ belong.astype("i4").T
    ensure(np.array_equal(count.sum(-1), take.sum(-1)))
    ensure(len(prefix) + max(map(len, tails)) < 32768)
    return dict(
        prefix=np.asarray(prefix, "i4"),
        tails=np.asarray(sum(tails, []), "i4"),
        ends=np.cumsum(list(map(len, tails)), dtype="i4"),
        labels=np.asarray(labels, "i4"),
        selected=first.astype("i4"),
        paid=np.packbits(take, axis=1),
        count=count.astype("i4"),
        length=belong.sum(1).astype("i4"),
    )


def read_probe(row):
    f = path(row["part"], int(row["index"]))
    ensure(signature(f) == row["sha"])
    with np.load(f) as d:
        v = {k: d[k] for k in d.files}
    prefix = v["prefix"].tolist()
    tails = [x.tolist() for x in np.split(v["tails"], v["ends"][:-1])]
    take = np.unpackbits(v["paid"], axis=1, count=len(prefix)).astype(bool)
    ensure(len(prefix) == int(row["prefix"]) and len(tails) == 3 and len(take) == int(row["views"]))
    ensure(np.array_equal(take.sum(1), v["count"].sum(1)))
    return prefix, tails, v["labels"].tolist(), take, v["count"], v["length"]
