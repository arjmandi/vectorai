"""Lightweight isolated first-choice probe. No source, question data or true locations."""

import resource
from time import perf_counter as clock

import numpy as np
import torch
from counter_reader import probability
from polarity_wire import marker, read
from qa_rate import combine
from relation_law import model
from safetensors import safe_open
from surface_public import lookup, tokenizer
from surface_reader import arrays


def setup(root):
    torch.set_num_threads(1)
    # Resolve NumPy's lazy module before the isolated file-access check begins.
    np.random.PCG64(0)
    tok = tokenizer(root)
    p = combine({**arrays(root / "inverse.npz"), **arrays(root / "regions.npz")})
    p.update(arrays(root / "turn-centers.npz"))
    p.update(arrays(root / "relation-order.npz"))
    with safe_open(str(root / "model.safetensors"), framework="np") as f:
        d = lookup(f.get_tensor("roberta.embeddings.word_embeddings.weight"), p["center"])
    public = model(d, arrays(root / "relation-attention.npz"))
    return p, public, marker(tok)


def predict(w, questions, shared):
    if questions:
        raise ValueError("This diagnostic ends before QA")
    p, public, dictionary = shared
    t = clock()
    pkt, info = read(w, p, dictionary)
    start = clock()
    q, calls = probability(pkt, p, public, pkt["method"])
    ids = p["groups"][pkt["g"], q.argmax(1)]
    end = clock()
    return dict(
        ids=ids,
        calls=calls,
        conflicts=info["conflicts"],
        discarded=info["discarded"],
        read_s=end - t,
        solve_s=end - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    import qa_reader

    qa_reader.setup = setup
    qa_reader.predict = predict
    qa_reader.main()
