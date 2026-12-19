"""Parity of live token creation, decisions and accounting with a fixed table. Never timed."""

import json

import numpy as np
from catboost import CatBoostClassifier
from sentencepiece import SentencePieceProcessor
from tokenizers import Tokenizer

from src.data import CACHE, OUT

from .beam_live import Encoded, handle, input_data
from .beam_policy import Data, run


class Lookup:
    def __init__(self):
        self.by_id = {}
        self.pad = 50283
        self.t = Tokenizer.from_file(str(CACHE / "ettin/tokenizer.json"))
        self.t.no_truncation()
        self.t.no_padding()
        self.pad = self.t.token_to_id("[PAD]")

    def run(self, ids, stage, batch=12):
        return np.array([self.by_id[stage, tuple(x)] for x in ids])

    def predict(self, ids):
        return np.array([self.by_id[0, tuple(x[x != self.pad])] for x in ids])


def check(split="tune", n=96, probe=False):
    d = Data(split, probe)
    idx, qs = input_data(split, n)
    tok = SentencePieceProcessor(model_file=str(CACHE / "beam/spm.model"))
    net = Lookup()
    run0 = Encoded(qs, tok, net)
    lex = CatBoostClassifier().load_model(str(OUT / "hot-links.cbm"))
    with np.load(CACHE / f"joint-pair-{split}.npz") as f:
        ptr = f["offsets"]
        raw = f["ids"]
    for i, a in enumerate(idx):
        for j in np.flatnonzero(np.isfinite(d.one[a])):
            seq = d.pool.sequence(a, j)
            assert np.array_equal(run0.sequence(i, j), seq)
            net.by_id[1, tuple(seq)] = d.one[a, j]
        for j, k in zip(*np.where(np.isfinite(d.two[a])), strict=True):
            seq = d.pool.sequence(a, j, k)
            assert np.array_equal(run0.sequence(i, j, k), seq)
            net.by_id[2, tuple(seq)] = d.two[a, j, k]
        for j in range(d.width[a]):
            p = 4 * a + j
            net.by_id[0, tuple(raw[ptr[p] : ptr[p + 1]])] = d.small[a, j]
            if probe:
                for t in (0, 1):
                    pair = d.ids[a, j][:: 1 - 2 * t]
                    seq = d.pool.sequence(a, *pair)
                    net.by_id[2, tuple(seq)] = d.obs[a, j, t]
    name = "beam_rule" if probe else "beam_gap"
    cfg = json.loads((OUT / (name + ".json")).read_text())
    for tag in ("beam1", "beam2"):
        cfg[tag] = dict(family=tag)
    for name, p in cfg.items():
        out, z, _, _ = handle(qs, net, net, lex, tok, p)
        ids = [(q.titles.index(a), q.titles.index(b)) for q, (a, b) in zip(qs, out, strict=True)]
        expected = d.model(name) if name.startswith("beam") else run(d, p["family"], p["config"])
        assert np.array_equal(np.sort(ids, axis=1), np.sort(expected.ids[idx], axis=1)), name
        assert np.array_equal(z[:, 0], expected.inputs[idx]), name
        assert np.array_equal(z[:, 1], expected.tokens[idx]), name
        assert np.array_equal(z[:, 2], expected.small[idx]), name
        print("checked", len(ids), name, flush=True)


if __name__ == "__main__":
    import sys

    check(probe="full" in sys.argv)
