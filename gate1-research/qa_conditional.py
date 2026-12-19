"""Candidate-specific attention using states regenerated from the current guess."""

import math

import numpy as np
from qa_flow import LAYERS, WINDOW, Equation, context, mix, probability


def conditional(net, x, alternatives):
    """Update each trial row with its own key and value and current remote messages.

    No alternative is a retrieved sentence. These vectors come from a public bank.
    """
    import torch

    with torch.inference_mode():
        vectors = net.embeddings.word_embeddings.weight
        n, k, d = alternatives.shape
        rows = min(WINDOW, n)
        padded = ((n + rows - 1) // rows) * rows
        batch = padded // rows
        num = rows + 2
        a = torch.zeros(batch, num, d, dtype=vectors.dtype)
        idx = torch.arange(n)
        a[:, 0] = vectors[101]
        a[idx // rows, idx % rows + 1] = torch.from_numpy(x).to(vectors.dtype)
        lengths = torch.tensor([rows] * (batch - 1) + [n - rows * (batch - 1)])
        a[torch.arange(batch), lengths + 1] = vectors[102]
        seg = torch.ones((batch, num), dtype=torch.long)
        seg[:, 0] = 0
        base = net.embeddings(inputs_embeds=a, token_type_ids=seg)
        pad = torch.arange(num)[None, :] >= lengths[:, None] + 2
        mask = pad[:, None, None, :].to(base.dtype) * torch.finfo(base.dtype).min
        pos = 1 + idx % rows
        variants = net.embeddings(
            inputs_embeds=torch.from_numpy(alternatives).to(base.dtype),
            token_type_ids=torch.ones(n, k, dtype=torch.long),
            position_ids=pos[:, None].expand(n, k),
        )
        if padded > n:
            variants = torch.cat((variants, base.new_zeros(padded - n, k, d)))
        variants = variants.reshape(batch, rows * k, d)
        self_pos = torch.arange(1, 1 + rows).repeat_interleave(k)
        for layer in net.encoder.layer[:LAYERS]:
            att = layer.attention.self
            heads = att.num_attention_heads
            axis = att.attention_head_size

            def split(t, heads=heads, axis=axis):
                return t.view(batch, -1, heads, axis).transpose(1, 2)

            query = split(att.query(variants))
            foreign_key = split(att.key(base))
            foreign_val = split(att.value(base))
            own_key = split(att.key(variants))
            own_val = split(att.value(variants))
            scores = query @ foreign_key.transpose(-1, -2)
            indices = self_pos[None, None, :, None].expand(batch, heads, -1, 1)
            scores.scatter_(-1, indices, (query * own_key).sum(-1, keepdim=True))
            weights = torch.softmax(scores / math.sqrt(axis) + mask, dim=-1)
            self_weight = weights.gather(-1, indices)
            update = weights @ foreign_val + self_weight * (
                own_val - foreign_val[:, :, self_pos, :]
            )
            attended = update.transpose(1, 2).reshape(batch, -1, d)
            variants = layer.feed_forward_chunk(layer.attention.output(attended, variants))
            base = layer(base, attention_mask=mask)[0]
        return variants.reshape(-1, k, d)[:n].contiguous().numpy()


def observed(h, groups, p):
    """Normalized lexical readout projected against each group's sign planes."""
    y = h @ p["inverse"] + p["position"][np.arange(len(h)) % WINDOW, None, :] - p["center"]
    y /= np.maximum(np.linalg.norm(y, axis=2, keepdims=True), 1.0e-10)
    coefficients = y @ p["vectors"][groups].transpose(0, 2, 1)
    return coefficients @ p["directions"][groups]


class Candidate(Equation):
    def __init__(self, wire, p, model, k=5, slope=10.0, prior=0.6, temperature=1.0, initial=1.0):
        super().__init__(wire, p, model, params=(3.0, 0.8, 1.0, 1.0))
        self.top = np.argsort(-self.x0, axis=1, kind="stable")[:, :k]
        blk = np.arange(len(self.top))[:, None], self.top
        self.x0 = self.x0[blk] / initial
        self.prior = self.prior[blk]
        self.bank = self.bank[blk]
        self.pos = self.pos[blk]
        self.valid = self.valid[blk]
        self.slope = slope
        self.strength = prior
        self.temp = temperature
        self.ids = p["groups"][self.g][blk]

    def response(self, x):
        self.rhs_calls += 1
        trial = conditional(self.model.bert, self.inputs(x), self.bank)
        return observed(trial, self.g, self.p)

    def decode_response(self, projections):
        likelihood = -np.logaddexp(0.0, -self.slope * self.b[:, None, :] * projections).sum(2)
        return np.where(self.valid, (likelihood + self.strength * self.prior) / self.temp, -1.0e3)

    def message(self, x):
        return self.decode_response(self.response(x))

    def hard_lift(self, x):
        return context(self.model, self.bank[np.arange(len(x)), x.argmax(1)])

    def inputs(self, x):
        return mix(probability(x), self.bank)
