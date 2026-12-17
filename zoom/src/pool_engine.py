"""Native half and single precision BERT and ModernBERT feature extraction."""

import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from .guten import check
from .net import Net, weights
from .pool import DIM, LIMITS, SPECIAL


class Engine(Net):
    def __init__(self, name, folder, dtype=mx.float16):
        self.name = name
        self.t = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.t.no_padding()
        self.t.no_truncation()
        self.dtype = dtype
        self.cfg = cfg = json.loads((folder / "config.json").read_bytes())
        self.h = cfg["num_attention_heads"]
        self.d = cfg["hidden_size"] // self.h
        self.layers = cfg["num_hidden_layers"]
        self.eps = cfg["layer_norm_eps"]
        self.pad = cfg["pad_token_id"]
        check(
            self.pad == 0
            and self.d * self.h == DIM
            and cfg["max_position_embeddings"] >= LIMITS[name]
        )
        for s in ["The index.", "Θέση trois", "   a tale... "]:
            x = self.t.encode(s).ids
            check(
                (x[0], x[-1]) == SPECIAL[name]
                and x[1:-1] == self.t.encode(s, add_special_tokens=False).ids
            )
        self.w = w = weights(folder, dtype)
        if name == "micro":
            check(cfg["model_type"] == "bert" and self.layers == 3)
            for i in range(self.layers):
                p = f"encoder.layer.{i}.attention.self."
                for suffix in [".weight", ".bias"]:
                    w[p + "qkv" + suffix] = mx.concatenate(
                        [w.pop(p + x + suffix) for x in ("query", "key", "value")]
                    )
        else:
            check(name == "bekko" and cfg["model_type"] == "modernbert" and self.layers == 4)
            check(
                cfg["norm_eps"] == self.eps
                and not cfg["norm_bias"]
                and not cfg["mlp_bias"]
                and not cfg["attention_bias"]
            )
        mx.eval(w)

    def bekko(self, x, mask):
        x = self.norm(self.w["embeddings.tok_embeddings.weight"][x], "embeddings.norm")
        a = mx.arange(x.shape[1])
        local = mask & (mx.abs(a[:, None] - a[None, :]) <= self.cfg["local_attention"] // 2)
        for i in range(self.layers):
            p = f"layers.{i}."
            u = self.norm(x, p + "attn_norm") if i else x
            z = self.linear(u, p + "attn.Wqkv")
            glob = i % self.cfg["global_attn_every_n_layers"] == 0
            theta = self.cfg["global_rope_theta" if glob else "local_rope_theta"]
            y = self.att(z, mask if glob else local, float(theta))
            x = x + self.linear(y, p + "attn.Wo")
            v = self.linear(self.norm(x, p + "mlp_norm"), p + "mlp.Wi")
            g, t = mx.split(v, 2, axis=-1)
            x = x + self.linear(nn.gelu(g) * t, p + "mlp.Wo")
        return self.norm(x, "final_norm")

    def raw(self, x, visible):
        if self.name == "micro":
            return self.forward(x, mx.zeros_like(x), visible, True)
        return self.bekko(x, visible[:, None, None, :])

    def hidden(self, ids, lengths):
        x = mx.array(ids)
        mask = mx.arange(x.shape[1])[None, :] < mx.array(lengths)[:, None]
        h = self.raw(x, mask)
        total = mx.where(mask[:, :, None], h.astype(mx.float32), 0).sum(axis=1)
        means = np.array(total) / lengths.astype("f")[:, None]
        check(np.isfinite(means).all() and len(means) == len(ids))
        return h, means

    @staticmethod
    def regions(states, mask):
        return np.array(mx.array(mask) @ states.astype(mx.float32))
