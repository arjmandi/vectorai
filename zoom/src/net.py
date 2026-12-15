"""Small frozen transformer inference for Apple Silicon. All checkpoints are safetensors."""

import json
import math
import string
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import BertWordPieceTokenizer, Tokenizer

mx.set_cache_limit(160 * 1024**2)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
RESULTS = ROOT / "results"
PROMPT = "Represent this sentence for searching relevant passages: "


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-10)


def tokenizer(name):
    folder = CACHE / name
    if name == "reader":
        t = BertWordPieceTokenizer(str(folder / "vocab.txt"), lowercase=True)._tokenizer
    elif name == "roberta":
        from tokenizers import ByteLevelBPETokenizer, processors

        t = ByteLevelBPETokenizer(str(folder / "vocab.json"), str(folder / "merges.txt"))._tokenizer
        t.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
    else:
        t = Tokenizer.from_file(str(folder / "tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    return t


def weights(folder, dtype):
    data = mx.load(str(folder / "model.safetensors"))
    ret = {
        key.removeprefix("bert.").removeprefix("roberta."): val.astype(dtype)
        for key, val in data.items()
        if not key.endswith(".position_ids")
    }
    return ret


class Net:
    """Forward only. Combines query, key and value projections into one GEMM."""

    def __init__(self, name, dtype=mx.float16):
        self.name = name
        folder = CACHE / name
        self.t = tokenizer(name)
        self.dtype = dtype
        self.cfg = cfg = json.loads((folder / "config.json").read_text())
        self.h = cfg["num_attention_heads"]
        self.d = cfg["hidden_size"] // self.h
        self.layers = cfg["num_hidden_layers"]
        self.eps = cfg.get("layer_norm_eps", 1e-5)
        self.pad = cfg["pad_token_id"]
        self.w = w = weights(folder, dtype)
        if name in ["ettin", "ettin400"]:
            for key, sub in [("d1", "2_Dense"), ("n1", "3_LayerNorm"), ("d2", "4_Dense")]:
                for k, v in weights(folder / sub, dtype).items():
                    w[key + "." + k.split(".")[-1]] = v
        else:
            for i in range(self.layers):
                p = f"encoder.layer.{i}.attention.self."
                for suffix in [".weight", ".bias"]:
                    w[p + "qkv" + suffix] = mx.concatenate(
                        [w.pop(p + x + suffix) for x in ("query", "key", "value")], axis=0
                    )
        if name == "colbert":
            self.punct = {self.t.token_to_id(k) for k in string.punctuation}
        mx.eval(w)

    def norm(self, x, p, eps=None):
        return mx.fast.layer_norm(
            x, self.w[p + ".weight"], self.w.get(p + ".bias"), eps or self.eps
        )

    def linear(self, x, p):
        w = self.w[p + ".weight"]
        if (b := self.w.get(p + ".bias")) is None:
            return x @ w.T
        return mx.addmm(b, x, w.T)

    def att(self, x, mask, theta=None):
        batch, n = x.shape[:2]
        q, k, v = map(
            lambda a: a.reshape(batch, n, self.h, self.d).transpose(0, 2, 1, 3),
            mx.split(x, 3, axis=-1),
        )
        if theta:
            q, k = [
                mx.fast.rope(u, self.d, traditional=False, base=theta, scale=1.0, offset=0)
                for u in (q, k)
            ]
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.d**-0.5, mask=mask)
        return y.transpose(0, 2, 1, 3).reshape(batch, n, -1)

    def modern(self, ids, mask):
        x = self.norm(self.w["embeddings.tok_embeddings.weight"][ids], "embeddings.norm")
        n = ids.shape[1]
        ar = mx.arange(n)
        local = mask & (mx.abs(ar[:, None] - ar[None, :]) <= self.cfg["local_attention"] // 2)
        for i in range(self.layers):
            p = f"layers.{i}."
            u = self.norm(x, p + "attn_norm") if i else x
            a = self.linear(u, p + "attn.Wqkv")
            is_global = i % self.cfg["global_attn_every_n_layers"] == 0
            x = x + self.linear(self.att(a, mask if is_global else local, 160000.0), p + "attn.Wo")
            v = self.linear(self.norm(x, p + "mlp_norm"), p + "mlp.Wi")
            g, t = mx.split(v, 2, axis=-1)
            x = x + self.linear(nn.gelu(g) * t, p + "mlp.Wo")
        u = self.norm(x[:, 0], "final_norm")
        return self.linear(self.norm(nn.gelu(self.linear(u, "d1")), "n1", 1e-5), "d2")[:, 0]

    def forward(self, ids, types, visible, raw=False):
        mask = visible[:, None, None, :]
        if self.name in ["ettin", "ettin400"]:
            return self.modern(ids, mask)
        w = self.w
        x = w["embeddings.word_embeddings.weight"][ids]
        offset = 2 if self.name == "roberta" else 0
        pos = w["embeddings.position_embeddings.weight"][offset : offset + ids.shape[1]]
        x = self.norm(
            (x + w["embeddings.token_type_embeddings.weight"][types]) + pos, "embeddings.LayerNorm"
        )
        for i in range(self.layers):
            p = f"encoder.layer.{i}."
            qkv = self.linear(x, p + "attention.self.qkv")
            y = self.linear(self.att(qkv, mask), p + "attention.output.dense")
            x = self.norm(x + y, p + "attention.output.LayerNorm")
            z = self.linear(nn.gelu(self.linear(x, p + "intermediate.dense")), p + "output.dense")
            x = self.norm(x + z, p + "output.LayerNorm")
        if raw:
            return x
        if self.name in ["reader", "roberta"]:
            return self.linear(x, "qa_outputs")
        if self.name == "msmarco":
            return self.linear(mx.tanh(self.linear(x[:, 0], "pooler.dense")), "classifier")[:, 0]
        if self.name == "colbert":
            return self.linear(x, "linear")
        return x[:, 0]

    def predict(self, ids, types=None, visible=None, raw=False):
        if visible is None:
            visible = ids != self.pad
        if types is None:
            types = np.zeros_like(ids)
        return np.array(
            self.forward(mx.array(ids), mx.array(types), mx.array(visible), raw).astype(mx.float32)
        )

    def batch(self, pairs, n=32, limit=384, detail=False, raw=False):
        """Sort only within a work chunk, never across policy decisions."""
        self.t.enable_truncation(max_length=limit)
        data = self.t.encode_batch(pairs)
        result = [None] * len(pairs)
        lens = np.array([len(row.ids) for row in data])
        order = np.argsort(lens, kind="stable")
        for k in range(0, len(pairs), n):
            sel = order[k : k + n]
            width = min(limit, math.ceil(int(lens[sel[-1]]) / 8) * 8)
            ids = np.full((len(sel), width), self.pad, np.int32)
            ty = np.zeros_like(ids)
            for i, j in enumerate(sel):
                row = data[j]
                ids[i, : lens[j]] = row.ids
                if self.name == "phrase":
                    ty[i, : lens[j]] = 1
                elif self.name != "roberta":
                    ty[i, : lens[j]] = row.type_ids
            out = self.predict(ids, ty, raw=raw)
            for i, j in enumerate(sel):
                if detail:
                    result[j] = (out[i, : lens[j]].copy(), data[j])
                else:
                    result[j] = out[i]
        return result if detail else np.asarray(result)

    def embed(self, texts, query=False, limit=384, batch=32):
        return normalize(
            np.concatenate(
                [
                    self.batch(
                        [(PROMPT if query else "") + s for s in texts[i : i + 1024]], batch, limit
                    )
                    for i in range(0, len(texts), 1024)
                ]
            )
        )


def late_vectors(net, texts, query=False, limit=None):
    """ColBERT checkpoints use unused0/unused1 and a fixed mask extension for queries."""
    maxlen = limit or (32 if query else 300)
    net.t.enable_truncation(max_length=maxlen - 1)
    items = net.t.encode_batch(texts)
    result = [None] * len(texts)
    lengths = np.array([len(t.ids) + 1 for t in items])
    order = np.argsort(lengths, kind="stable")
    for base in range(0, len(order), 32):
        sel = order[base : base + 32]
        width = maxlen if query else int(lengths[sel[-1]])
        ids = np.full((len(sel), width), 103 if query else 0, np.int32)
        mask = np.zeros_like(ids, dtype=bool)
        for i, j in enumerate(sel):
            tok = items[j].ids
            ids[i, : len(tok) + 1] = [tok[0], 1 if query else 2, *tok[1:]]
            mask[i, : len(tok) + 1] = True
        vectors = normalize(net.predict(ids, visible=mask))
        if not query:
            mask &= ~np.isin(ids, list(net.punct))
        for i, j in enumerate(sel):
            result[j] = vectors[i].copy() if query else vectors[i][mask[i]].copy()
    return np.array(result) if query else result
