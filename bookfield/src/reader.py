"""Read only portable coefficients and shared weights. No book, training or teacher files."""

import argparse
import json
from functools import cached_property

import numpy as np
import torch
from tokenizers import Tokenizer

from .field import ROOT, WEIGHTS, exact_root, load, neural_root
from .memory import SPANS, get_level
from .tokenflow import lexical_read, table
from .values import load_values

OUT = ROOT / "output"


def choose(scores, k, stratified=False):
    """The stratified policy spends one output slot per successive narrative region."""
    if k < 1:
        raise ValueError("k must be positive")
    k = min(k, len(scores))
    if stratified:
        return np.array(
            [chunk[scores[chunk].argmax()] for chunk in np.array_split(np.arange(len(scores)), k)]
        )
    return np.argsort(-scores, kind="stable")[:k]


def latent_at(book, ix, r=33, method="learned"):
    """Widen the requested positions by the field stencil, without reading teacher activations."""
    with np.load(OUT / f"{book}-latent.npz") as data:
        raw = data["packed"].reshape(-1, 144)
    n = len(raw)
    at = np.array([ix, (ix - 1) % n, (ix + 1) % n, (ix + 2) % n])
    bits = np.unpackbits(raw[at], axis=2, bitorder="little")
    c = bits.reshape(4, len(ix), 384, 3) @ np.asarray([1, 2, 4], np.uint16)
    addr = (c[0] << 9) + (c[1] << 6) + (c[2] << 3) + c[3]
    return table(3, r, method)[addr]


def predict(values, vocab):
    """Full WordPiece dictionary search, without filtering to book vocabulary."""
    with torch.inference_mode():
        y = torch.from_numpy(vocab.T.copy())
        x = torch.from_numpy(values)
        return torch.cat([(a @ y).argmax(1) for a in x.split(256)]).numpy()


class Reader:
    def __init__(self, book, channel="latent", nodes=33):
        if book not in ("alice", "oz") or channel not in ("latent", "lexical", "exact"):
            raise ValueError("unknown book or value channel")
        if not 2 <= nodes <= 65537:
            raise ValueError("choose 2 through 65537 grid nodes")
        self.book = book
        self.channel = channel
        self.nodes = nodes
        self.model = load()
        self.tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
        with np.load(OUT / f"{book}-{channel}.npz") as data:
            self.offsets = data["offsets"].astype(int)
        self.leaf = get_level(book)

    @cached_property
    def symbols(self):
        if self.channel == "lexical":
            return lexical_read(self.book, 64, self.nodes)[0]
        if self.channel == "exact":
            return load_values(self.book, "exact")[0]
        raise ValueError("latent values are computed on demand")

    @cached_property
    def query_encoder(self):
        from .encoder import Encoder

        return Encoder()

    @cached_property
    def dictionary(self):
        return np.load(OUT / "dictionary.npy")

    def decode(self, anchors):
        ids = np.asarray(anchors, dtype=int)
        if ids.size == 0:
            return []
        if min(ids) < 0 or max(ids) >= len(self.offsets) - 1:
            raise ValueError("passage outside book")
        indices = [np.arange(self.offsets[a], self.offsets[a + 1]) for a in ids]
        ix = np.concatenate(indices)
        if self.channel == "latent":
            w = np.load(OUT / "probe.npy")
            z = latent_at(self.book, ix, self.nodes)
            syms = predict(z @ w[:-1] + w[-1], self.dictionary)
        else:
            syms = self.symbols[ix]
        tokens = np.split(syms, np.cumsum(list(map(len, indices)))[:-1])
        return [
            dict(
                id=int(a),
                chapter=int(self.leaf.chapter[a]),
                tokens=len(row),
                text=self.tok.decode(row.tolist(), skip_special_tokens=False),
            )
            for a, row in zip(ids, tokens, strict=True)
        ]

    def score(self, query=None, span=1, method="diffusion"):
        m = get_level(self.book, span)
        if query is None:
            query = m.centre()
        if isinstance(query, str):
            query = self.query_encoder.question(query)
        s, b = m.params(query)
        if method == "diffusion":
            z = neural_root(self.model, b, self.nodes)
        elif method in ("attention", "attention_blend"):
            from .attention_flow import probability

            logits = 10 * s if method == "attention" else 4 * (b @ WEIGHTS)
            z = probability(logits, self.nodes)
        elif method == "gradient_exact":
            z = exact_root(b)
        elif method == "weighted":
            z = b @ WEIGHTS
        elif method == "projected":
            z = s
        else:
            raise ValueError("unknown ranker")
        return m, z

    def read(self, query=None, span=1, k=3, stratified=False, method="diffusion"):
        m, z = self.score(query, span, method)
        choice = choose(z, k, stratified)
        if query is None:
            choice = np.sort(choice)
        rows = self.decode(m.anchors[choice])
        for i, row in zip(choice, rows, strict=True):
            row.update(score=float(z[i]), start=int(m.first[i]), stop=int(m.end[i]))
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", choices=["alice", "oz"])
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--question", help="Embed a new question with local MiniLM")
    g.add_argument(
        "--preset",
        type=int,
        choices=range(1, 37),
        help="Recorded question number for an offline read",
    )
    g.add_argument("--passage", type=int, help="Decode a zero-based passage number directly")
    parser.add_argument("--span", type=int, choices=SPANS, default=1)
    parser.add_argument("--nodes", type=int, default=33)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument(
        "--stratified", action="store_true", help="Spread output across successive regions"
    )
    parser.add_argument("--channel", choices=["latent", "lexical", "exact"], default="latent")
    parser.add_argument(
        "--ranker",
        choices=[
            "diffusion",
            "gradient_exact",
            "projected",
            "weighted",
            "attention",
            "attention_blend",
        ],
        default="diffusion",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    reader = Reader(args.book, args.channel, args.nodes)
    query = args.question
    if args.preset:
        query = np.load(OUT / f"{args.book}-queries.npy")[args.preset - 1]
    if args.passage is not None:
        rows = reader.decode([args.passage])
    else:
        rows = reader.read(query, args.span, args.count, args.stratified, args.ranker)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
