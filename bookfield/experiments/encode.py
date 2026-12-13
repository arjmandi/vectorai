import numpy as np
import torch

from src.encoder import Encoder
from src.memory import SPANS, encode_level, levelpath
from src.values import serialise

from .common import BOOKS, OUT, TMP, labels, passages, pooled, token


def main():
    torch.set_num_threads(4)
    enc = Encoder()
    (OUT / "tokenizer.json").write_bytes((TMP / "minilm/tokenizer.json").read_bytes())
    for b in BOOKS:
        raw = passages(b)
        lengths = np.array([len(enc.tok.encode(p["text"], add_special_tokens=False)) for p in raw])
        chapter = np.array([p["ch"] for p in raw], np.uint16)
        h = pooled(b)["hidden"]
        for scale in SPANS:
            m = encode_level(h, chapter, scale)
            m.dump(levelpath(b, scale))
            print(b, scale, len(m.code), levelpath(b, scale).stat().st_size)
        ids = token(b, "ids")
        serialise(b, ids, lengths, enc.vocab)
        q = enc.features([r["question"] for r in labels(b)])
        np.savez(TMP / f"{b}-questions.npz", **q)
        np.save(OUT / f"{b}-queries.npy", q["hidden"])


if __name__ == "__main__":
    main()
