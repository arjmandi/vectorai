"""Validate the exact attention identity and a logical global token extension."""

import math
import time

import numpy as np
import torch

from src.encoder import Encoder

from .common import BOOKS, dump, passages, token, write


def replicator(logits, steps):
    p = torch.ones_like(logits) / logits.size(1)
    h = 1 / steps

    def rhs(x):
        return x * (logits - (x * logits).sum(1, keepdims=True))

    for _ in range(steps):
        k = rhs(p)
        midpoint = rhs(p + h * k / 2)
        m = rhs(p + h * midpoint / 2)
        n = rhs(p + h * m)
        p += h / 6 * (k + 2 * midpoint + 2 * m + n)
    return p


def potential(q, k, v):
    y = torch.zeros((len(q), v.shape[1]), dtype=q.dtype, requires_grad=True)
    total = torch.logsumexp(q @ k.T / math.sqrt(k.shape[1]) + y @ v.T, dim=1).sum()
    return torch.autograd.grad(total, y)[0]


def head_report(q, k, v):
    logits = q @ k.T / math.sqrt(k.shape[1])
    target = logits.softmax(-1) @ v
    err = abs(target - potential(q, k, v))
    rows = []
    for steps in [8, 16, 32, 64, 128]:
        p = replicator(logits, steps)
        e = abs(p @ v - target)
        rows.append(
            dict(
                steps=steps,
                max_coord_error=e.max().item(),
                mean_coord_error=e.mean().item(),
                max_mass_error=abs(p.sum(1) - 1).max().item(),
                min_prob=p.min().item(),
            )
        )
    return err.max().item(), rows


def whole(b, enc):
    text = passages(b)[0]["text"]
    inp = enc.tok([text], return_tensors="pt")
    with torch.no_grad():
        y = enc.model(**inp, output_attentions=True, output_hidden_states=True)
        layer = enc.layer
        h = y.hidden_states[-2]
        q, k, v = [f(h)[0, :, :32].double() for f in (layer.query, layer.key, layer.value)]
    local, local_rows = head_report(q, k, v)
    native = abs(potential(q, k, v) - y.attentions[-1][0, 0].double() @ v).max().item()
    # Quantized contextual rows, not a second forward pass over all tokens.
    q, k, v = [
        torch.tensor(np.array(token(b, f)[:, :32]), dtype=torch.float32) for f in ("q", "k", "v")
    ]
    sampled = q[torch.linspace(0, len(q) - 1, 12).long()]
    global_err, global_rows = head_report(sampled.double(), k.double(), v.double())
    started = time.perf_counter()
    result = []
    for batch in q.split(256):
        att = (batch @ k.T / math.sqrt(32)).softmax(-1)
        result.append(att @ v)
    full = torch.cat(result, 0)
    elapsed = time.perf_counter() - started
    assert torch.isfinite(full).all()
    return [
        dict(book=b, scope="native" if i == 0 else "global", **r)
        for i, rs in enumerate([local_rows, global_rows])
        for r in rs
    ], dict(
        native_tokens=int(inp.input_ids.shape[1]),
        max_abs_potential_local=local,
        native_model_vs_potential=native,
        global_queries_checked=len(sampled),
        max_abs_potential_global=global_err,
        global_tokens=len(q),
        pair_scores=len(q) ** 2,
        tile_rows=256,
        seconds=elapsed,
        global_output_norm=float(full.norm()),
    )


def main():
    torch.set_num_threads(5)
    enc = Encoder()
    rows = []
    stats = {}
    for b in BOOKS:
        extra, s = whole(b, enc)
        print(b, s, flush=True)
        stats[b] = s
        rows += extra
    write("replicator", rows)
    dump("heads", stats)


if __name__ == "__main__":
    main()
