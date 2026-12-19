"""Static vocabulary representations. No loading or running repository Python code."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-12)


class Table:
    def __init__(self, home, name):
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        if name not in ("mrl", "sse", "potion", "shimmer"):
            raise ValueError("Check table")
        folder = Path(home)
        self.name = name
        self.t = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.t.no_padding()
        self.t.no_truncation()
        self.vocab = self.t.get_vocab_size()
        self.unk = self.t.token_to_id("[UNK]") if name in ("potion", "shimmer") else None
        self.layers = load_file(folder / "model.safetensors")
        if name == "shimmer":
            self.config = json.loads((folder / "config.json").read_bytes())
            self.weights = sparse.csr_matrix(
                tuple(self.layers["embeddings." + k] for k in ("data", "indices", "indptr")),
                shape=(self.vocab, self.vocab),
            )
            self.diagonal = self.weights.diagonal()
            self.query = self.diagonal ** self.config["norm_coefficient"]
        else:
            self.weights = self.layers["embeddings" if name == "potion" else "embedding.weight"]
        if self.weights.shape[0] != self.vocab:
            raise ValueError("Wrong number of rows")

    def tokens(self, texts):
        # The default sparse reader truncates to 2,048 tokens. For these
        # CPU benchmarks use all dense input and the sparse checkpoint limit.
        eq = self.t.encode_batch(texts, add_special_tokens=False)
        index = [b.ids for b in eq]
        if self.unk is not None:
            index = [[i for i in row if i != self.unk] for row in index]
        if self.name == "shimmer":
            lim = self.config["max_length"]
            index = [x[:lim] for x in index]
        return index

    def pool(self, counts, query):
        bag = counts.tocsr()
        if self.name == "shimmer":
            if query:
                z = bag.copy()
                z.data = np.sqrt(z.data) * self.query[z.indices]
                z.eliminate_zeros()
                return z
            n = np.maximum(1, bag @ self.diagonal) ** (-self.config["length_exponent"])
            z = bag @ self.weights
            v = z.data**0.7 * np.repeat(n, np.diff(z.indptr))
            k = self.config["k1"]
            z.data = v * (1 + k) / (v + k)
            return z
        y = bag @ self.weights
        y /= np.maximum(1, np.asarray(bag.sum(1)))
        if self.name == "sse":
            y = self.layers["dyt.beta"] * np.tanh(
                y * self.layers["dyt.alpha"] + self.layers["dyt.bias"]
            )
        return normalize(y)

    def encode(self, texts, query=False, chunk=1024):
        if not len(texts) or chunk < 1:
            raise ValueError("Empty texts or block")
        blocks = []
        for i in range(0, len(texts), chunk):
            rows = self.tokens(texts[i : i + chunk])
            counts = bag_of_terms(rows, self.vocab)
            blocks.append(self.pool(counts, query))
        return (
            sparse.vstack(blocks, format="csr")
            if self.name == "shimmer"
            else np.concatenate(blocks)
        )


def bag_of_terms(rows, vocab):
    ptr = np.r_[0, np.cumsum([len(x) for x in rows])].astype("i")
    ids = np.fromiter((i for row in rows for i in row), "i", count=ptr[-1])
    v = sparse.csr_matrix((np.ones(len(ids), "f"), ids, ptr), shape=(len(ptr) - 1, vocab))
    v.sum_duplicates()
    return v


def similarity(q, d):
    prod = q @ d.T
    return prod.toarray() if sparse.issparse(prod) else prod
