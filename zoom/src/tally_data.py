"""Whole-word RoBERTa inputs with a unique observation for every source word."""

import json
from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np

from .data import CACHE, ROOT
from .edge_data import digest
from .enumeration import DIR, Request, arrange, pack, supervision

BASE = CACHE / "roberta"
HOME = DIR / "tally"
CHECKPOINT = "ac5db66fdcfecb400345d09787b71009d60805ef9883451071669cf951b5e2c7"
REVISION = "adc3b06f79f797d1c575d5479d6f5efe54a9e3b4"
BOS, PAD, EOS = 0, 1, 2
STAGES = (4, 8, 12)


@cache
def verify_base():
    files = json.loads((ROOT / "sources.json").read_text())
    for name in ("config.json", "model.safetensors", "vocab.json", "merges.txt"):
        item = files["roberta/" + name]
        if f"/{REVISION}/" not in item["url"] or item["sha256"] != digest(BASE / name):
            raise ValueError(f"Different RoBERTa source {name}")
    if files["roberta/model.safetensors"]["sha256"] != CHECKPOINT:
        raise ValueError("Check initial checkpoint")


@cache
def tokenizer():
    from tokenizers import ByteLevelBPETokenizer

    t = ByteLevelBPETokenizer(
        str(BASE / "vocab.json"), str(BASE / "merges.txt"), add_prefix_space=False
    )
    if [t.token_to_id(v) for v in ("<s>", "<pad>", "</s>")] != [BOS, PAD, EOS]:
        raise ArithmeticError("Unexpected specials")
    return t


@lru_cache(maxsize=180000)
def pieces(token):
    out = tuple(tokenizer().encode(token, add_special_tokens=False).ids)
    if not out:
        raise ValueError("Word yielded no positions")
    return out


def words(words):
    return [pieces((" " if i else "") + w) for i, w in enumerate(words)]


def flatten(xs):
    return tuple(v for a in xs for v in a)


def raw(tokens):
    return tuple(tokenizer().encode(" ".join(tokens), add_special_tokens=False).ids)


def encode(x, verify=False, width=512, overlap=96):
    if not isinstance(x, Request) or not x.words or not x.question:
        raise ValueError("Expected complete inference inputs")
    q = flatten(words(x.question))
    w = words(x.words)
    # arrange reserves a leading and an inner separator. One extra
    # separator at the end of the question implements <s> q </s></s> p </s>.
    ans = arrange((*q, EOS), w, width, overlap)
    for seq in ans.pieces:
        seq[0] = BOS
        seq[ans.offset - 1] = EOS
        seq[-1] = EOS
    if verify:
        ans.verify(w)
        if q != raw(x.question) or flatten(w) != raw(x.words):
            raise ArithmeticError("Joined byte-pair encoding differs")
        for seq in ans.pieces:
            if (
                len(seq) > width
                or tuple(seq[: ans.offset]) != (BOS, *q, EOS, EOS)
                or seq[-1] != EOS
            ):
                raise ArithmeticError("Malformed pair layout")
    return ans


def roundup(n, unit):
    if n < 1 or unit < 1:
        raise ValueError("Check positive size")
    return (n + unit - 1) // unit * unit


@dataclass
class Batch:
    ids: np.ndarray
    visible: np.ndarray
    left: np.ndarray
    right: np.ndarray
    pieces: np.ndarray
    pooled: np.ndarray
    valid: np.ndarray
    marked: np.ndarray
    counts: np.ndarray

    def arrays(self):
        return (
            self.ids,
            self.visible,
            self.left,
            self.right,
            self.pieces,
            self.pooled,
            self.valid,
            self.marked,
            self.counts,
        )


def batch(inputs, references=None, multiple=16):
    if not inputs:
        raise ValueError("Empty group")
    ids, shape, loc, mask = pack(inputs)
    n, m = mask.shape
    rows, width = ids.shape
    padded = roundup(width, multiple)
    if padded > 512:
        raise ValueError("Window too long")
    ids[shape == 0] = PAD
    reserved = padded - width
    ids = np.pad(ids.astype("i"), ((0, 0), (0, reserved)), constant_values=PAD)
    visible = np.pad(shape != 0, ((0, 0), (0, reserved)))
    owner = loc[0].astype("i")
    left = (padded * owner + loc[1]).astype("i")
    right = (padded * owner + loc[2]).astype("i")
    pooled = np.zeros((n, rows), "f")
    index = 0
    for i, x in enumerate(inputs):
        stop = index + len(x.pieces)
        pooled[i, index:stop] = 1.0 / len(x.pieces)
        index = stop
    if references is not None:
        if len(references) != n or any(
            len(r.x.words) != len(v.owner) for r, v in zip(references, inputs, strict=True)
        ):
            raise ValueError("Wrong supervision")
        _, target = supervision(references, m)
    else:
        target = np.zeros((n, m, 2), bool)
    cnt = target[:, :, 0].sum(1).astype("i")
    if np.any(target[~mask]) or not np.array_equal(target[:, :, 1].sum(1), cnt):
        raise ArithmeticError("Unmatched endpoint")
    return Batch(ids, visible, left, right, owner, pooled, mask, target.astype("f"), cnt)


def ordering(inputs, seed=None, size=16):
    """Shuffle within equal shapes and shuffle groups for training."""
    if size < 1:
        raise ValueError("Check batch size")
    rng = np.random.default_rng(seed)
    initial = np.arange(len(inputs)) if seed is None else rng.permutation(len(inputs))
    stats = [a.work() for a in inputs]
    order = sorted(initial.tolist(), key=lambda i: (stats[i][1], stats[i][0]))
    groups = [order[j : j + size] for j in range(0, len(order), size)]
    if seed is not None:
        rng.shuffle(groups)
    return groups


def divide(inputs, group, limit=1536, multiple=16):
    current = []
    width = rows = 0
    for i in group:
        w, r = inputs[i].work()
        w = roundup(w, multiple)
        if current and max(width, w) * (rows + r) > limit:
            yield current
            current = []
            width = rows = 0
        width = max(w, width)
        rows += r
        current.append(i)
    if current:
        yield current
