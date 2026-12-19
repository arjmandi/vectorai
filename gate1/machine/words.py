"""Public seven-slot wording readout. No clause bank or source-specific vocabulary."""

import numpy as np


def logits(z, bank):
    h = np.tanh(z @ bank["w1"] + bank["b1"])
    return h @ bank["w2"] + bank["b2"]


def predict(z, bank):
    raw = logits(z, bank)
    idx = bank["offsets"]
    return np.stack(
        [
            bank["values"][start:stop][raw[:, start:stop].argmax(axis=1)]
            for start, stop in zip(idx[:-1], idx[1:], strict=True)
        ],
        axis=1,
    )


def decode(codes, bank):
    vocab = bank["vocab"]
    return [" ".join(vocab[j] for j in row if j > 0) for row in codes]


def codes(sentences, bank):
    idx = {word: i for i, word in enumerate(bank["vocab"])}
    width = len(bank["offsets"]) - 1
    out = np.zeros((len(sentences), width), dtype=int)
    for i, line in enumerate(sentences):
        words = line.split()
        if len(words) > width:
            raise ValueError("Too many words for the public controlled decoder")
        out[i, : len(words)] = [idx.get(w, -1) for w in words]
    return out
