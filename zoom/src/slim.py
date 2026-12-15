"""Small independent readers with one shared WordPiece tokenization and exact offsets."""

import json

import mlx.core as mx
import mlx.nn as nn

from .net import CACHE, Net, tokenizer


class Slim(Net):
    def __init__(self, variant, dtype=mx.float16):
        self.name = "reader"
        self.variant = variant
        directory = CACHE / "slim" / variant
        self.t = tokenizer("reader")
        self.dtype = dtype
        self.cfg = c = json.loads((directory / "net.json").read_text())
        self.h = c["num_attention_heads"]
        self.d = c["hidden_size"] // self.h
        self.layers = c["num_hidden_layers"]
        self.eps = c["layer_norm_eps"]
        self.pad = c["pad_token_id"]
        self.w = w = {
            k: v.astype(dtype) for k, v in mx.load(str(directory / "converted.safetensors")).items()
        }
        for i in range(self.layers):
            p = f"encoder.layer.{i}.attention.self."
            for suffix in [".weight", ".bias"]:
                w[p + "qkv" + suffix] = mx.concatenate(
                    [w.pop(p + x + suffix) for x in ("query", "key", "value")], axis=0
                )
        mx.eval(w)

    def forward(self, ids, types, visible, raw=False):
        if self.cfg["model_type"] == "bert":
            return super().forward(ids, types, visible, raw)
        if self.cfg["model_type"] != "electra":
            raise ValueError("Check architecture")
        mask = visible[:, None, None, :]
        w = self.w
        x = (
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.token_type_embeddings.weight"][types]
        )
        pos = w["embeddings.position_embeddings.weight"][: ids.shape[1]]
        x = self.linear(self.norm(x + pos, "embeddings.LayerNorm"), "embeddings_project")
        for i in range(self.layers):
            p = f"encoder.layer.{i}."
            y = self.linear(
                self.att(self.linear(x, p + "attention.self.qkv"), mask),
                p + "attention.output.dense",
            )
            x = self.norm(x + y, p + "attention.output.LayerNorm")
            z = self.linear(nn.gelu(self.linear(x, p + "intermediate.dense")), p + "output.dense")
            x = self.norm(x + z, p + "output.LayerNorm")
        return x if raw else self.linear(x, "qa_outputs")
