"""Encode every unit, preserving input length and addresses even when chunking."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .portrait import ensure

SIZE = 384
ROOM = 254


def digest(path: Path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize(x):
    z = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(z, axis=1)
    ensure(np.isfinite(z).all() and (n > 1e-12).all())
    return z / n[:, None]


@dataclass
class Chunks:
    indices: np.ndarray
    raw: list
    lengths: np.ndarray
    words: np.ndarray

    @classmethod
    def split(cls, entries, room=ROOM):
        ensure(len(entries) and 1 <= room <= 510)
        ix, seq = [], []
        size = np.array(list(map(len, entries)))
        ensure((size > 0).all())
        for i, ids in enumerate(entries):
            for start in range(0, len(ids), room):
                ix.append(i)
                seq.append([101, *ids[start : start + room], 102])
        part = np.array(ix)
        lengths = np.array(list(map(len, seq)))
        ensure(np.array_equal(np.bincount(part, lengths - 2), size))
        return cls(part, seq, lengths, size)

    def packed(self, infer, batch=48, limit=3072):
        ensure(batch > 0 and limit >= self.lengths.max())
        order = np.argsort(self.lengths, kind="stable")
        total = np.zeros((len(self.words), SIZE), float)
        pos = 0
        calls = padded = 0
        while pos < len(order):
            end = min(len(order), pos + batch)
            while (end - pos) * self.lengths[order[end - 1]] > limit:
                end -= 1
            keep = order[pos:end]
            width = self.lengths[keep[-1]]
            raw = np.zeros((len(keep), width), dtype="i8")
            for i, j in enumerate(keep):
                raw[i, : self.lengths[j]] = self.raw[j]
            emb = normalize(infer(raw))
            ensure(emb.shape == (len(keep), SIZE))
            np.add.at(total, self.indices[keep], emb * (self.lengths[keep, None] - 2))
            padded += raw.size
            calls += 1
            pos = end
        v = normalize(total).astype("f2")
        ensure(np.max(abs(np.linalg.norm(v.astype(float), axis=1) - 1)) < 0.001)
        return v, dict(
            calls=calls,
            padded=padded,
            pieces=int(self.words.sum()),
            chunks=len(order),
            divided=int((self.words > ROOM).sum()),
            maximum=int(self.words.max()),
        )


class Encoder:
    def __init__(self, path):
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModel

        torch.set_num_threads(1)
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True).cpu().eval()
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        ensure(
            self.model.config.hidden_size == SIZE
            and self.model.config.pad_token_id == 0
            and self.tokenizer.token_to_id("[CLS]") == 101
            and self.tokenizer.token_to_id("[SEP]") == 102
        )
        self.files = {
            p: digest(path / p) for p in ("model.safetensors", "config.json", "tokenizer.json")
        }

    def apply(self, raw):
        import torch

        x = torch.from_numpy(raw)
        with torch.inference_mode():
            result = self.model(input_ids=x, attention_mask=(x != 0).long()).last_hidden_state[:, 0]
            return result.numpy()

    def __call__(self, texts):
        entries = [v.ids for v in self.tokenizer.encode_batch(texts, add_special_tokens=False)]
        return Chunks.split(entries).packed(self.apply)
