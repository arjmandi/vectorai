"""Test official sparse and dense tables before evaluating new retrieval systems."""

import numpy as np
import torch

from src.data import CACHE
from src.static_tables import Table, similarity

from .common import write
from .dictionary_fetch import HOME
from .volume_data import full


def load(tag):
    return Table(CACHE / "static" / "0_StaticEmbedding" if tag == "mrl" else HOME / tag, tag)


def dense(t, texts):
    # Independent EmbeddingBag reference using PyTorch, in the released order.
    entries = [v.ids for v in t.t.encode_batch(texts, add_special_tokens=False)]
    w = torch.tensor(t.weights)
    x = torch.tensor([i for v in entries for i in v], dtype=torch.long)
    ptr = torch.tensor(np.r_[0, np.cumsum([len(v) for v in entries[:-1]])])
    z = torch.nn.functional.embedding_bag(x, w, ptr, mode="mean")
    if t.name == "sse":
        alpha, beta, bias = [torch.tensor(t.layers["dyt." + p]) for p in ("alpha", "beta", "bias")]
        z = beta * torch.tanh(z * alpha + bias)
    return torch.nn.functional.normalize(z, dim=1).numpy()


def verify():
    from model2vec import StaticModel
    from model2vec.sparse import SparseStaticModel

    x = full(0)
    q = x["questions"][:32] + [
        "Repeated word, word, or question?",
        "why the cat?",
        "\u0001q [UNK] 12345",
    ]
    d = x["docs"][:384] + ["fox " * 5000, "nothing really", "why the cat?"]
    rows = []
    for tag in ("mrl", "sse", "potion", "shimmer"):
        t = load(tag)
        if tag in ("mrl", "sse"):
            a, b = dense(t, q), dense(t, d)
        elif tag == "potion":
            m = StaticModel.from_pretrained(HOME / tag)
            a, b = m.encode(q, max_length=None), m.encode(d, max_length=None)
        else:
            m = SparseStaticModel.from_pretrained(HOME / tag)
            a, b = m.encode_query(q), m.encode_document(d)
        qa = t.encode(q, True)
        da = t.encode(d)
        left = similarity(a, b)
        right = similarity(qa, da)
        error = np.abs(left - right)
        row = dict(
            model=tag,
            q=len(q),
            d=len(d),
            pairs=error.size,
            average=error.mean(),
            maximum=error.max(),
            change=(left.argmax(1) != right.argmax(1)).sum(),
            vocab=t.vocab,
            dimension=t.weights.shape[1],
        )
        print(row, np.unravel_index(error.argmax(), error.shape), flush=True)
        rows.append(row)
        np.testing.assert_allclose(left, right, atol=0.00003, rtol=0.0002)
    write("dictionary_parity", rows)


if __name__ == "__main__":
    verify()
