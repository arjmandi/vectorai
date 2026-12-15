"""Independent inference for the released ATLOP checkpoint described in EDGES.md."""

import math
from dataclasses import dataclass
from functools import cache

import torch
from tokenizers import Tokenizer
from torch.nn import functional as f

from .edge_data import CKPT, DIR, codes, digest, pairs

D = 768
HEADS = 12
BLOCK = 64


@cache
def tokenizer():
    tok = Tokenizer.from_file(str(DIR / "atlop-tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


@cache
def ids(token):
    return tuple(tokenizer().encode(token, add_special_tokens=False).ids)


@dataclass(frozen=True)
class Packing:
    prefix: str = "all"
    marker: str = "star"
    cut: str = "omit"
    repeat: bool = False

    def __post_init__(self):
        if self.prefix not in ("all", "rest", "none", "joined", "first"):
            raise ValueError("Check word spacing")
        if self.marker not in ("star", "space", "adjacent"):
            raise ValueError("Check marker")
        if self.cut not in ("omit", "end", "cap", "first"):
            raise ValueError("Check truncation")

    @property
    def label(self):
        return f"{self.prefix}.{self.marker}.{self.cut}.{'each' if self.repeat else 'one'}"


@dataclass(frozen=True)
class Packed:
    tokens: tuple
    locations: tuple
    lines: tuple
    before_clip: int


def pack(doc, spec):
    starts = {}
    ends = {}
    for group in doc.entities:
        for m in group:
            a = (m.sentence, m.start)
            b = (m.sentence, m.stop - 1)
            starts[a] = starts.get(a, 0) + 1
            ends[b] = ends.get(b, 0) + 1
    marker = ids(" *" if spec.marker == "space" else "*")
    if len(marker) != 1:
        raise ValueError("Expected one token")
    address = {}
    tokens = [0]
    lines = [-1]
    for s, sentence in enumerate(doc.lines):
        for j, word in enumerate(sentence):
            key = s, j
            address[key] = len(tokens)
            a = starts.get(key, 0)
            b = ends.get(key, 0)
            if not spec.repeat:
                a = int(a > 0)
                b = int(b > 0)
            before = len(tokens)
            if a:
                if spec.marker == "adjacent":
                    tokens.extend(ids(" *") * a)
                else:
                    tokens.extend(marker * a)
            first = len(tokens) == 1
            leading = (
                spec.prefix == "all"
                or (spec.prefix == "rest" and not first)
                or (spec.prefix == "first" and j > 0)
                or (spec.prefix == "joined" and j > 0 and not a)
            )
            tokens.extend(ids((" " if leading else "") + word))
            tokens.extend(ids("*") * b if spec.marker == "adjacent" else marker * b)
            lines.extend([s] * (len(tokens) - before))
    locations = []
    for group in doc.entities:
        ix = []
        for m in group:
            p = address.get((m.sentence, m.start))
            if p is None:
                continue
            if p < 511 or (p == 511 and spec.cut == "end"):
                ix.append(p)
            elif spec.cut == "cap":
                ix.append(510)
            elif spec.cut == "first":
                ix.append(0)
        locations.append(tuple(ix))
    return Packed(
        tuple(tokens[:511] + [2]), tuple(locations), tuple(lines[:511] + [-1]), len(tokens) + 1
    )


def linear(state, stem, x):
    return f.linear(x, state[stem + ".weight"], state[stem + ".bias"])


def norm(state, stem, x):
    return f.layer_norm(x, (D,), state[stem + ".weight"], state[stem + ".bias"], 1e-5)


class Reader:
    def __init__(self):
        path = DIR / "best.pt"
        if digest(path) != CKPT:
            raise ValueError("Expected pinned weights")
        obj = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        self.w = obj["model"]
        self.shift = float(obj["shift"])
        if (
            tuple(sorted(obj["rel2id"], key=obj["rel2id"].get)) != codes()
            or obj["cfg"]["emb_size"] != D
            or obj["cfg"]["block_size"] != BLOCK
        ):
            raise ValueError("Different model")
        self.proj = []
        for layer in range(12):
            p = f"encoder.encoder.layer.{layer}.attention.self."
            self.proj.append(
                tuple(
                    torch.cat([self.w[p + q + "." + k] for q in ("query", "key", "value")])
                    for k in ("weight", "bias")
                )
            )

    def start(self, tokens):
        x = torch.tensor(tokens, dtype=torch.long)
        stem = "encoder.embeddings."
        z = self.w[stem + "word_embeddings.weight"][x]
        z = z + self.w[stem + "token_type_embeddings.weight"][0]
        positions = (x != 1).long().cumsum(0) * (x != 1).long() + 1
        z = z + self.w[stem + "position_embeddings.weight"][positions]
        return norm(self.w, stem + "LayerNorm", z)

    def next(self, x, k, attention=False):
        w = self.w
        p = f"encoder.encoder.layer.{k}."
        n = len(x)
        t = f.linear(x, *self.proj[k]).view(n, 3, HEADS, BLOCK).permute(1, 2, 0, 3)
        q, key, v = t.unbind(0)
        if attention:
            att = torch.softmax((q @ key.transpose(-1, -2)) / math.sqrt(BLOCK), dim=-1)
            y = att @ v
        else:
            y = f.scaled_dot_product_attention(q[None], key[None], v[None])[0]
            att = None
        y = y.transpose(0, 1).reshape(n, D)
        a = norm(
            w, p + "attention.output.LayerNorm", x + linear(w, p + "attention.output.dense", y)
        )
        b = f.gelu(linear(w, p + "intermediate.dense", a))
        return norm(w, p + "output.LayerNorm", a + linear(w, p + "output.dense", b)), att

    def encode(self, record):
        x = self.start(record.tokens)
        for k in range(12):
            x, att = self.next(x, k, k == 11)
        return x, att

    def subjects(self, x, att, locations):
        rep = []
        clues = []
        for loc in locations:
            if len(loc) == 1:
                rep.append(x[loc[0]])
                clues.append(att[:, loc[0]])
            elif loc:
                rep.append(torch.logsumexp(x[list(loc)], 0))
                clues.append(att[:, list(loc)].mean(1))
            else:
                rep.append(torch.zeros_like(x[0]))
                clues.append(torch.zeros_like(att[:, 0]))
        return torch.stack(rep), torch.stack(clues)

    def interaction(self, x, basis, clues, heads, tails, eps=1e-5):
        focus = (clues[heads] * clues[tails]).mean(1)
        focus = focus / (focus.sum(1, keepdim=True) + eps)
        context = focus @ x
        a = linear(self.w, "head_ext", torch.cat((basis[heads], context), dim=1)).tanh()
        b = linear(self.w, "tail_ext", torch.cat((basis[tails], context), dim=1)).tanh()
        return a, b, focus

    def score(self, a, b):
        grid = a.view(-1, HEADS, BLOCK, 1) * b.view(-1, HEADS, 1, BLOCK)
        out = linear(self.w, "bilinear", grid.flatten(1))
        return out[:, 1:] - out[:, :1]

    def read(self, x, att, record, eps=1e-5, chunk=128):
        basis, clues = self.subjects(x, att, record.locations)
        h, t = pairs(len(basis))
        all_scores = []
        for i in range(0, len(h), chunk):
            a, b, _ = self.interaction(x, basis, clues, h[i : i + chunk], t[i : i + chunk], eps)
            all_scores.append(self.score(a, b))
        return torch.cat(all_scores) if all_scores else torch.empty((0, 96), dtype=torch.float32)

    @torch.inference_mode()
    def __call__(self, record, eps=1e-5):
        x, att = self.encode(record)
        return self.read(x, att, record, eps)
