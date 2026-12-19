"""Independent inference adapter for the public Span NLI BERT base checkpoint.

Follows Hitachi America & Stanford's ContractNLI encoding and reduction conventions.
https://github.com/stanfordnlp/contract-nli-bert (Apache 2.0)
https://huggingface.co/nikotang/span-nli-bert-base
"""

import hashlib
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .clause_data import CACHE

DIR = CACHE / "bert"
SHA = "12e2951142577a28db3d3abb5fc5b7d5050a4f7503826998af749b642eb16e3a"


def pieces(text, bounds):
    """The original loader splits at literal spaces and at either end of a boundary."""
    cuts = {v for a in bounds for v in a}
    starts = []
    words = []
    for i, c in enumerate(text):
        if c == " ":
            continue
        if not i or text[i - 1] == " " or i in cuts:
            starts.append(i)
            words.append("")
        words[-1] += c
    ids = {}
    for j, (i, _) in enumerate(bounds):
        owner = max(0, bisect_right(starts, i) - 1)
        ids.setdefault(owner, []).append(j)
    return words, ids


def encode(t, text, bounds):
    words, ids = pieces(text, bounds)
    tokens = []
    markers = {}
    for k, out in enumerate(t.encode_batch(words, add_special_tokens=False)):
        if k in ids:
            markers[len(tokens)] = ids[k]
            tokens.append(30522)
        tokens.extend(out.ids)
    return tokens, markers


def windows(length, positions, budget, overlap=64):
    """Cover every marker together with its following text, allowing overlapping views."""
    markers = sorted(positions)
    if not markers or markers[0] < 0 or markers[-1] >= length or budget <= overlap or overlap < 0:
        raise ValueError("Malformed coverage problem")
    edges = markers + [length]
    start = 0
    k = 0
    while k < len(markers):
        a, b = edges[k : k + 2]
        if b - a > budget:
            start = a
            k += 1
        else:
            start = max(start, b - budget)
            k = bisect_right(edges, start + budget) - 1
        end = min(length, start + budget)
        yield start, end
        start = edges[k] - overlap


@dataclass
class Work:
    ids: list
    split: int
    doc: int
    topic: int
    pack: list


def requests(t, qids, doc, i, j, base):
    prefix = [101, *qids[:256], 102]
    ids, marks = doc
    for start, end in windows(len(ids), marks, 511 - len(prefix)):
        selectors = [
            (len(prefix) + k - start, base + s)
            for k, sp in marks.items()
            if start <= k < end
            for s in sp
        ]
        yield Work(prefix + ids[start:end] + [102], len(prefix), i, j, selectors)


def prepare(documents, keys, queries, limit=None):
    """Return all packed inputs grouped by document then topic."""
    from tokenizers import Tokenizer

    # The vocabularies have identical hashes. The local tokenizer also preserves BERT case folding.
    assert (DIR / "vocab.txt").read_bytes() == (CACHE.parent / "bge/vocab.txt").read_bytes()
    t = Tokenizer.from_file(str(CACHE.parent / "bge/tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    qids = [encode(t, q, [])[0] for q in queries]
    out = []
    base = 0
    for i, d in enumerate(documents):
        view = encode(t, d["text"], d["spans"])
        for j, q in enumerate(qids):
            out.extend(requests(t, q, view, i, j, base))
            if limit and len(out) >= limit:
                return out
        base += len(d["spans"])
    return out


class Public:
    def __init__(self):
        import torch
        from transformers import BertConfig, BertModel

        with open(DIR / "pytorch_model.bin", "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("Wrong baseline checkpoint")
        state = torch.load(DIR / "pytorch_model.bin", weights_only=True, map_location="cpu")
        self.bert = BertModel(BertConfig.from_json_file(DIR / "config.json")).eval()
        self.cls = torch.nn.Linear(768, 3)
        self.span = torch.nn.Linear(768, 2)
        assert torch.equal(state.pop("bert.embeddings.position_ids"), torch.arange(512)[None, :])
        for name, model in [
            ("bert", self.bert),
            ("class_outputs", self.cls),
            ("span_outputs", self.span),
        ]:
            model.load_state_dict(
                {
                    k.removeprefix(name + "."): state.pop(k)
                    for k in list(state)
                    if k.startswith(name + ".")
                },
                strict=True,
            )
        assert not state
        self.count = sum(
            p.numel() for m in (self.bert, self.cls, self.span) for p in m.parameters()
        )

    def __call__(self, batch):
        import torch

        x = np.zeros((len(batch), 512), np.int64)
        seg = np.zeros_like(x)
        for i, r in enumerate(batch):
            x[i, : len(r.ids)] = r.ids
            seg[i, r.split : len(r.ids)] = 1
        with torch.inference_mode():
            h = self.bert(
                input_ids=torch.from_numpy(x),
                attention_mask=torch.from_numpy(x != 0).long(),
                token_type_ids=torch.from_numpy(seg),
            )
            cls = self.cls(h.pooler_output).numpy().astype("d")
            val = self.span(h.last_hidden_state).numpy().astype("d")
        return softmax(cls, axis=-1), softmax(val, axis=-1)[:, :, 1]


class Combine:
    def __init__(self, n, ids, topics=17):
        self.p = np.zeros((ids, topics))
        self.mass = np.zeros_like(self.p)
        self.verdict = np.zeros((n, topics, 3))
        self.w = np.zeros((n, topics))

    def add(self, batch, c, v):
        for r, q, y in zip(batch, c, v, strict=True):
            for ix, j in r.pack:
                self.p[j, r.topic] += y[ix]
                self.mass[j, r.topic] += 1
            # The implementation averages the evidence score over ALL positions, even padding.
            w = y.mean()
            self.verdict[r.doc, r.topic] += q * w
            self.w[r.doc, r.topic] += w

    def finish(self, strict=True):
        if strict and (not (self.mass > 0).all() or not (self.w > 0).all()):
            raise ValueError("Incomplete reports")
        return self.p / np.maximum(self.mass, 1), self.verdict / np.where(self.w > 0, self.w, 1)[
            ..., None
        ]
