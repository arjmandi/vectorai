"""CPU reverse mode through the frozen 32M cross-encoder and gated attention."""

import json

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .azalea import PROJECT, projection


class Reader:
    def __init__(self, config, weights, project=PROJECT):
        self.cfg = config
        self.w = weights
        self.h = config["num_attention_heads"]
        self.d = config["hidden_size"] // self.h
        self.n = config["num_hidden_layers"]
        self.pad = config["pad_token_id"]
        self.radius = config["local_attention"] // 2
        self.stride = config["global_attn_every_n_layers"]
        self.eps = config["layer_norm_eps"]
        self.project = torch.from_numpy(projection(self.h * self.d, project)).to(
            self.w["d1.weight"].dtype
        )
        self.freq = (160000.0 ** (-torch.arange(0, self.d, 2, dtype=torch.float64) / self.d)).to(
            self.project.dtype
        )

    @classmethod
    def open(cls, path):
        cfg = json.loads((path / "config.json").read_bytes())
        if (
            cfg["hidden_size"] != 384
            or cfg["num_hidden_layers"] != 10
            or cfg["num_attention_heads"] != 6
        ):
            raise ValueError("Wrong architecture")
        w = load_file(path / "model.safetensors")
        for a, b in (("2_Dense", "d1"), ("3_LayerNorm", "n1"), ("4_Dense", "d2")):
            for k, v in load_file(path / a / "model.safetensors").items():
                w[b + "." + k.split(".")[-1]] = v
        return cls(cfg, {k: v.float() for k, v in w.items()})

    def norm(self, x, name):
        return F.layer_norm(
            x, (x.shape[-1],), self.w[name + ".weight"], self.w.get(name + ".bias"), self.eps
        )

    def linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def run(self, ids, visible, query, gate=None, fields=True):
        """Gate adds [batch, token] to logits at every receiver in every head."""
        ids = torch.as_tensor(ids)
        visible = torch.as_tensor(visible)
        query = torch.as_tensor(query)
        batch, n = ids.shape
        if gate is not None:
            gate = torch.as_tensor(gate, dtype=self.project.dtype)
            if gate.shape != ids.shape or not torch.isfinite(gate).all():
                raise ValueError("Visibility mismatch")
        if (
            ids.shape != visible.shape
            or visible.shape != query.shape
            or visible.dtype != torch.bool
            or query.dtype != torch.bool
            or not visible[:, 0].all()
            or (query & ~visible).any()
            or not query.any(1).all()
        ):
            raise ValueError("Check question and passage masks")
        ar = torch.arange(n)
        mask = visible[:, None, None, :]
        local = mask & ((ar[:, None] - ar).abs() <= self.radius)
        # A padded receiver can have no live neighbor inside the local radius.
        # Let these receivers see CLS. No real query ever reads a padded key.
        local = local | ((~visible)[:, None, :, None] & (ar == 0)[None, None, None, :])
        pos = ar[:, None] * self.freq
        cos, sin = pos.cos(), pos.sin()

        def rotate(x):
            a, b = x.chunk(2, -1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

        x = self.norm(self.w["embeddings.tok_embeddings.weight"][ids], "embeddings.norm")
        probs = []
        live = []
        for i in range(self.n):
            name = f"layers.{i}."
            u = self.norm(x, name + "attn_norm") if i else x
            q, k, v = (
                self.linear(u, name + "attn.Wqkv")
                .view(batch, n, 3, self.h, self.d)
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            z = (rotate(q) @ rotate(k).transpose(-1, -2)) * (self.d**-0.5)
            if gate is not None:
                z = z + gate[:, None, None, :]
            z = z.masked_fill(~(mask if i % self.stride == 0 else local), -torch.inf)
            if fields:
                if i == 0:
                    z.requires_grad_()
                live.append(z)
            a = z.softmax(-1)
            if fields:
                probs.append(a.detach())
            o = (a @ v).transpose(1, 2).reshape(batch, n, self.h * self.d)
            x = x + self.linear(o, name + "attn.Wo")
            g, t = self.linear(self.norm(x, name + "mlp_norm"), name + "mlp.Wi").chunk(2, -1)
            x = x + self.linear(F.gelu(g) * t, name + "mlp.Wo")
        u = self.norm(x[:, 0], "final_norm")
        score = self.linear(self.norm(F.gelu(self.linear(u, "d1")), "n1"), "d2")[:, 0]
        if not fields:
            return score.detach().numpy().copy()
        derivatives = torch.autograd.grad(score.sum(), live)
        if not torch.isfinite(score).all():
            raise ArithmeticError("Nonfinite gate response")
        with torch.no_grad():
            stack = []
            zero = 0.0
            worst = 0.0
            source = query.to(self.project.dtype)
            focus = (source / source.sum(1, keepdim=True))[:, None, :, None]
            inbound = (visible / visible.sum(1, keepdim=True)).to(self.project.dtype)[
                :, None, :, None
            ]
            for a, g in zip(probs, derivatives, strict=True):
                zero = max(zero, float(g.sum(-1).abs().max()))
                worst = max(worst, float((g.abs() * ~mask).max()))
                vals = torch.stack(
                    [
                        a[:, :, 0],
                        (a * focus).sum(2),
                        (a * inbound).sum(2),
                        (a * source[:, None, None, :]).sum(3),
                        g.sum(2),
                        g.abs().sum(2),
                    ],
                    -1,
                )
                stack.append(vals)
            summary = torch.stack(stack, dim=2).permute(0, 3, 2, 1, 4).contiguous()
            states = self.norm(x, "final_norm") @ self.project
            return score.detach().numpy().copy(), summary.numpy(), states.numpy(), zero, worst
