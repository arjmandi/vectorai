"""One source encoding and reusable projections for a family of question likelihoods."""

from dataclasses import dataclass

import numpy as np
import torch

from .guten import check
from .magnolia import HEADS, LAYERS


def heads(x):
    return x.view(x.shape[:2] + (HEADS, 64)).transpose(1, 2)


def merge(x):
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], -1)


def edge(raw, prob, multiplier, adjoint):
    """Derivatives for scaling K and V from the adjoint of the weights multiplying V."""
    d = adjoint * multiplier
    k = raw * prob * (d - (d * prob).sum(-1, keepdim=True))
    v = adjoint * prob
    return k, v


@dataclass(frozen=True)
class Snapshot:
    hidden: torch.Tensor
    keys: tuple
    visible: torch.Tensor
    query: torch.Tensor
    active: torch.Tensor
    first: torch.Tensor
    penalty: torch.Tensor


@dataclass(frozen=True)
class Response:
    ll: np.ndarray
    token: np.ndarray
    slope: np.ndarray
    signal: np.ndarray
    err: float
    pad: float
    norm: float


class Memory:
    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)
        c = self.model.config
        check(
            c.num_layers == c.num_decoder_layers == LAYERS
            and c.num_heads == HEADS
            and c.d_kv == 64
            and c.d_model == 512
            and not c.tie_word_embeddings
            and c.decoder_start_token_id == 0
        )
        self.dec = model.decoder
        for b in self.dec.block:
            cross = b.layer[1].EncDecAttention
            check(all(k.bias is None for k in (cross.k, cross.v, cross.q, cross.o)))

    @classmethod
    def load(cls, model):
        from transformers import T5ForConditionalGeneration

        return cls(T5ForConditionalGeneration.from_pretrained(model, local_files_only=True))

    def open(self, src, tgt):
        x, y = map(torch.as_tensor, (src, tgt))
        check(
            x.ndim == y.ndim == 2
            and len(x) == len(y)
            and x.size(1) <= 512
            and y.size(1) <= 512
            and bool((x[:, 0] != 0).all() and (y[:, 0] != 0).all())
        )
        visible = x.ne(0)
        active = y.ne(0)
        for mask in (visible, active):
            check(not bool(((~mask[:, :-1]) & mask[:, 1:]).any()))
        h = self.model.encoder(input_ids=x, attention_mask=visible).last_hidden_state
        first = self.dec.embed_tokens(self.model._shift_right(y))
        t = first.shape[1]
        bias = self.dec.block[0].layer[0].SelfAttention.compute_bias(t, t)
        bias = bias.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), -torch.inf)
        bank = []
        for layer in self.dec.block:
            ca = layer.layer[1].EncDecAttention
            bank.append((heads(ca.k(h)).transpose(-2, -1), heads(ca.v(h))))
        return Snapshot(h, tuple(bank), visible, y, active, first, bias)

    def loss(self, d, h):
        lp = self.model.lm_head(h).log_softmax(-1).gather(-1, d.query[..., None])[..., 0]
        token = lp * d.active
        return token.sum(1) / d.active.sum(1), token

    def plain(self, d, alpha, derivative=False):
        # Independent check through native decoder layers, including fresh projections.
        s = torch.broadcast_to(
            torch.as_tensor(alpha, dtype=d.hidden.dtype), d.visible.shape
        ).clone()
        s.requires_grad_(derivative)
        h = self.dec(
            input_ids=self.model._shift_right(d.query),
            encoder_hidden_states=d.hidden * s[..., None],
            encoder_attention_mask=d.visible,
            use_cache=False,
        ).last_hidden_state
        score, token = self.loss(d, h)
        g = torch.autograd.grad(score.sum(), s)[0] if derivative else None
        return score.detach().numpy(), token.detach().numpy(), g.numpy() if derivative else None

    def read(self, d, alpha, derivative=True):
        s = torch.broadcast_to(
            torch.as_tensor(alpha, dtype=d.hidden.dtype), d.visible.shape
        ).clone()
        check(bool(s.isfinite().all()))
        s.requires_grad_(derivative)
        strength = s[:, None, None, :]
        x = d.first
        hist = []
        for layer, (k, v) in zip(self.dec.block, d.keys, strict=True):
            left, cross, ff = layer.layer
            la = left.SelfAttention
            y = left.layer_norm(x)
            loc = heads(la.q(y)) @ heads(la.k(y)).transpose(-2, -1)
            x = x + la.o(merge((loc + d.penalty).softmax(-1) @ heads(la.v(y))))
            ca = cross.EncDecAttention
            raw = heads(ca.q(cross.layer_norm(x))) @ k
            r = (raw * strength).masked_fill(~d.visible[:, None, None, :], -torch.inf)
            a = r.softmax(-1)
            paid = a * strength
            hist.append((raw, a, paid))
            x = x + ca.o(merge(paid @ v))
            x = ff(x)
        score, token = self.loss(d, self.dec.final_layer_norm(x))
        check(bool(score.isfinite().all()))
        if not derivative:
            return score.detach().numpy()
        g, *ad = torch.autograd.grad(score.sum(), [s, *(p for _, _, p in hist)])
        with torch.no_grad():
            stack = []
            pad = norm = 0
            active = d.active[:, None, :, None]
            count = active.sum(2)
            for (r, p, _), adj in zip(hist, ad, strict=True):
                key, value = edge(r, p, strength, adj)
                both = key + value
                v = p * active
                check(bool((both * ~active == 0).all()))
                pad = max(
                    pad,
                    float((~d.visible[:, None, None, :] * (p + key.abs() + value.abs())).amax()),
                )
                norm = max(norm, float((p.sum(-1) - 1).abs().amax()))
                row = torch.stack(
                    [
                        v.sum(2) / count,
                        v.amax(2),
                        key.sum(2),
                        value.sum(2),
                        both.abs().sum(2),
                        both.abs().amax(2),
                        (key.abs() + value.abs()).sum(2),
                    ],
                    -1,
                )
                stack.append(row)
            field = torch.cat(stack, dim=1).transpose(1, 2)
            err = float((field[:, :, :, 2:4].sum((2, 3)) - g).abs().amax())
            check(bool(field.isfinite().all() and g.isfinite().all()))
            return Response(score.numpy(), token.numpy(), g.numpy(), field.numpy(), err, pad, norm)
