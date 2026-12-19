"""Public MiniLM used once to encode a book and separately to embed new questions."""

import json
import re

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .field import ROOT

CODES = ("input", "hidden", "q", "k", "v", "context", "attn")
TEST = ("alice", "oz")
TRAIN = ("glass", "wild")


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def read(book):
    return json.loads((ROOT / "data" / f"{book}.json").read_text())


def batch_text(chapters, tok, limit=96):
    """Make disjoint passages with sentence or paragraph boundaries where possible."""
    records = []
    for chapter in chapters:
        pieces = []
        for p in chapter["paragraphs"]:
            fragments = re.split(r"(?<=[.!?])\s+(?=[“‘A-Z])|(?<=[”’])\s+(?=[“‘A-Z])", p)
            for s in fragments:
                words = s.split()
                while words:
                    k = len(words)
                    while (
                        k > 1
                        and len(tok.encode(" ".join(words[:k]), add_special_tokens=False)) > limit
                    ):
                        k -= 1
                    pieces.append(" ".join(words[:k]))
                    words = words[k:]
        cur = ""
        for s in pieces:
            trial = (cur + " " + s).strip()
            if cur and len(tok.encode(trial, add_special_tokens=False)) > limit:
                records.append(dict(ch=chapter["number"], text=cur))
                cur = s
            else:
                cur = trial
        if cur:
            records.append(dict(ch=chapter["number"], text=cur))
    source = " ".join(s for c in chapters for s in c["paragraphs"])
    assert source == " ".join(r["text"] for r in records)
    for i, r in enumerate(records):
        r["id"] = i
    return records


class Encoder:
    def __init__(self):
        folder = ROOT / "tmp" / "minilm"
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            folder, local_files_only=True, attn_implementation="eager"
        ).eval()
        self.layer = self.model.encoder.layer[-1].attention.self
        self.vocab = self.model.embeddings.word_embeddings.weight.detach().numpy().copy()

    @torch.inference_mode()
    def features(self, texts, details=False):
        group = []
        full = {k: [] for k in CODES}
        full["ids"] = []
        for start in range(0, len(texts), 32):
            rows = texts[start : start + 32]
            inp = self.tok(rows, padding=True, return_tensors="pt")
            if inp.input_ids.shape[1] > 256:
                raise ValueError("input too long")
            out = self.model(**inp, output_hidden_states=True, output_attentions=True)
            x = out.hidden_states[-2]
            mask = inp.attention_mask.bool()
            valid = mask.clone()
            valid[:, 0] = False
            valid[torch.arange(len(rows)), mask.sum(1) - 1] = False
            q, k, v = [f(x) for f in (self.layer.query, self.layer.key, self.layer.value)]
            attn = out.attentions[-1]
            ctx = (
                (attn @ v.view(*v.shape[:2], 12, 32).transpose(1, 2))
                .transpose(1, 2)
                .reshape(v.shape)
            )
            # Scores alone with a fixed-width position convention across input lengths.
            signature = torch.nn.functional.pad(attn.mean(1), (0, 256 - attn.shape[-1]))
            values = dict(
                input=self.model.embeddings.word_embeddings(inp.input_ids),
                hidden=out.last_hidden_state,
                q=q,
                k=k,
                v=v,
                context=ctx,
                attn=signature,
            )
            pooled = {}
            for name, t in values.items():
                pooled[name] = normalize(
                    ((t * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]).numpy()
                )
                if details:
                    full[name].append(t[valid].numpy().astype(np.float16))
            if details:
                full["ids"].append(inp.input_ids[valid].numpy().astype(np.uint16))
            group.append(pooled)
        pooled = {k: np.concatenate([g[k] for g in group]) for k in CODES}
        if details:
            return pooled, {k: np.concatenate(v) for k, v in full.items()}
        return pooled

    @torch.inference_mode()
    def question(self, text):
        inp = self.tok([text], return_tensors="pt")
        if inp.input_ids.shape[1] > 256:
            raise ValueError("question must fit within 256 WordPieces")
        return normalize(self.model(**inp).last_hidden_state.mean(1).numpy()[0])


def main():
    torch.set_num_threads(5)
    enc = Encoder()
    cache = ROOT / "tmp"
    np.save(cache / "vocab.npy", enc.vocab)
    for book in TEST + TRAIN:
        records = batch_text(read(book), enc.tok)
        (cache / f"{book}-passages.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=1) + "\n"
        )
        p, h = enc.features([r["text"] for r in records], True)
        np.savez(cache / f"{book}-pooled.npz", **p)
        for k, v in h.items():
            np.save(cache / f"{book}-{k}.npy", v)
        tokens = enc.tok(
            [" ".join(r["text"] for r in records)], add_special_tokens=False, verbose=False
        )["input_ids"][0]
        assert np.array_equal(tokens, h["ids"])
        print(book, len(records), len(h["ids"]), len(np.unique(h["ids"])), flush=True)


if __name__ == "__main__":
    main()
