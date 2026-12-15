"""Training-only token banks used to replace both sides of late interaction."""

import json

import numpy as np

from .data import CACHE
from .edge_data import digest
from .vertex_atlas import V, ids
from .vertex_data import MODEL, N, ptr, text, titles

HOME = CACHE / "twins"
SOURCE = CACHE / "train.json"
SQUAD = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
SEED = 49703
QUERY = 1643
EXTRA = 16384
ARTIFICIAL = 32768
PASSAGES = 8192
LENGTH = 64
PAD, CLS, SEP, MASK = 0, 101, 102, 103


class Tokenize:
    def __init__(self):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=N - 1)
        self.tokenizer.no_padding()

    def many(self, strings):
        if not strings:
            raise ValueError("No questions")
        seq = self.tokenizer.encode_batch(strings)
        return prompted([v.ids for v in seq])

    def single(self, string):
        return prompted([self.tokenizer.encode(string).ids])


def prompted(streams):
    z = np.full((len(streams), N), MASK, dtype="<u2")
    z[:, 0] = CLS
    z[:, 1] = 1
    for j, t in enumerate(streams):
        if not 2 <= len(t) <= N - 1 or t[0] != CLS or t[-1] != SEP or min(t) < 0 or max(t) >= V:
            raise ValueError("Invalid input ids")
        z[j, 2 : len(t) + 1] = t[1:]
    return z


def validate_codes(z, document):
    length = LENGTH if document else N
    if (
        z.ndim != 2
        or not len(z)
        or z.shape[1] != length
        or z.dtype.kind not in "iu"
        or z.max() >= V
        or z.min() < 0
        or np.any(z[:, 0] != CLS)
        or np.any(z[:, 1] != (2 if document else 1))
    ):
        raise ValueError("Check bounds and prompt")
    if document:
        if np.any(z[:, -1] != SEP):
            raise ValueError("Invalid document boundary")
        return np.ones(z.shape, bool)
    # A literal [MASK] inside the question stays visible. Only the cells
    # after the final separator have zero attention as keys.
    ends = N - 1 - np.argmax((z == SEP)[:, ::-1], axis=1)
    vis = np.arange(N)[None, :] <= ends[:, None]
    if np.any(ends < 2) or not np.all(z[np.arange(len(z)), ends] == SEP) or np.any(z[~vis] != MASK):
        raise ValueError("Invalid query expansion")
    return vis


def novel_inputs():
    questions = []
    for b in titles("train"):
        questions.extend(json.loads(text(b).read_bytes())["questions"])
    if len(questions) != QUERY:
        raise ValueError("Wrong number of novel inputs")
    return questions


def general_inputs(rng):
    if digest(SOURCE) != SQUAD:
        raise ValueError("Wrong training file")
    data = json.loads(SOURCE.read_bytes())["data"]
    raw = [q["question"].strip() for a in data for p in a["paragraphs"] for q in p["qas"]]
    if len(raw) != 87599:
        raise ValueError("Wrong question selection")
    ix = rng.permutation(len(raw))[: 3 * EXTRA]
    return [raw[i] for i in ix[:EXTRA]] + [
        raw[i] + " " + raw[j] for i, j in zip(ix[EXTRA : 2 * EXTRA], ix[2 * EXTRA :], strict=True)
    ]


def substitutions(rng, templates, n, k):
    if templates.ndim != 2 or len(templates) == 0 or n < 1 or k < 1 or k > templates.shape[1] - 3:
        raise ValueError("No room for insertions")
    out = templates[rng.integers(len(templates), size=n)].copy()
    # Restrict substitutions to the visible interior. Each template has
    # enough space and the final SEP position stays fixed.
    ends = out.shape[1] - 1 - np.argmax((out == SEP)[:, ::-1], axis=1)
    if np.min(ends - 2) < k or np.any(out[np.arange(n), ends] != SEP):
        raise ValueError("Template too short")
    weight = rng.random((n, out.shape[1]))
    weight[:, :2] = 2
    weight[np.arange(out.shape[1])[None, :] >= ends[:, None]] = 2
    places = np.argsort(weight, axis=1, kind="stable")[:, :k]
    tokens = np.arange(999, V)
    symbols = np.concatenate(
        [rng.permutation(tokens) for _ in range((n * k + len(tokens) - 1) // len(tokens))]
    )
    out[np.arange(n)[:, None], places] = symbols[: n * k].reshape(n, k)
    return out


def make_query(tokenizer):
    rng = np.random.default_rng(SEED)
    books = novel_inputs()
    extra = general_inputs(rng)
    source = tokenizer.many(books + extra)
    probes = substitutions(rng, source[:QUERY], ARTIFICIAL, 8)
    z = np.vstack((source, probes))
    validate_codes(z, False)
    return z, books + extra


def make_passages():
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for b in titles("train"):
        words = ids(b)
        starts, counts = ptr(b)[:-1], np.diff(ptr(b))
        interior = LENGTH - 3
        loc = starts[counts >= LENGTH]
        if len(loc):
            cells = loc + 2 + rng.integers(counts[counts >= LENGTH] - LENGTH + 1)
            rows.append(words[cells[:, None] + np.arange(interior)])
    x = np.vstack(rows)
    template = np.empty((len(x), LENGTH), dtype="<u2")
    template[:, 0] = CLS
    template[:, 1] = 2
    template[:, -1] = SEP
    template[:, 2:-1] = x
    z = substitutions(rng, template, PASSAGES, 30)
    validate_codes(z, True)
    return z
