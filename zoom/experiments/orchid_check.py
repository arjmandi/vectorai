"""Distinguish sensitivity of a head from the actual response of the full final position."""

from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.folio_mask import causal
from src.folio_reader import tokens
from src.orchid import ensure, read_probe
from src.orchid_device import direct, field, index, prepare, summarize

from .orchid_read import collect, loaded, table

SAMPLE = 8


def compare(net, d, tails):
    """Serial native transformer on the same prefix. Model logits for the same tied labels."""

    class Fixed:
        def __init__(self, n, state):
            self.offset = n
            self.state = state

        def update_and_fetch(self, k, v):
            return tuple(
                mx.concatenate([old[None, :, : self.offset, :], x], axis=2)
                for old, x in zip(self.state, (k, v), strict=True)
            )

    out = []
    for tail in tails:
        h = net.model.embed_tokens(tokens(tail))
        for layer, old in zip(net.layers, d.prefixes, strict=True):
            h = layer(h, causal(d.n, len(tail)), Fixed(d.n, old))
        y = net.model.embed_tokens.as_linear(net.model.norm(h[:, -1:]))
        out.append(mx.take(y[0, 0], index(d.labels)).astype(mx.float32))
    result = mx.stack(out)
    mx.eval(result)
    return np.asarray(result)


def audit(net, row, j):
    t = clock()
    prefix, tails, labels, mask, _, _ = read_probe(row)
    d, _, _ = prepare(net, prefix, tails, labels)
    r = field(net, d)
    z, log = summarize(d, mask, r)
    ref = compare(net, d, tails)
    v = direct(net, d, mask[0], 0.0)
    err = float(np.max(abs(v - z["score"])))
    ensure(err < 1e-4)
    diff = z["logits"] - ref
    disparity = abs(diff - diff.mean(1, keepdims=True)).max(1)
    rng = np.random.default_rng(61403 + j)
    # Loss at the zero intervention and projection sums of each proposed quotation.
    aa = np.asarray(r[2])[..., : d.n]
    gg = np.asarray(r[3])[..., : d.n]
    keep = []
    first = 0
    for level in ("short", "medium", "long"):
        end = first + int(row[level])
        avail = np.flatnonzero(mask[first:end].any(axis=1)) + first
        if not len(avail):
            first = end
            continue
        take = int(rng.choice(avail))
        first = end
        x = mask[take]
        p = aa[..., x].astype(float).sum(-1)
        g = gg[..., x].astype(float).sum(-1)
        tangent = g.sum((0, 1))
        numerical = (direct(net, d, x, 0.125) - direct(net, d, x, -0.125)) / 0.25
        for frac, col in ((0.125, None), (0.5, 8), (0.95, 10)):
            predicted = (g * frac / (1 - frac * p)).sum((0, 1))
            if col:
                np.testing.assert_allclose(
                    predicted, frac * z["features"][take, :, :, col].sum(1), atol=2e-5, rtol=3e-4
                )
            measured = v - direct(net, d, x, float(np.log1p(-frac)))
            for q in range(3):
                keep.append(
                    dict(
                        i=j,
                        level=level,
                        offer=take,
                        tokens=int(x.sum()),
                        request=q,
                        drop=frac,
                        derivative=tangent[q],
                        finite=numerical[q],
                        first_order=frac * tangent[q],
                        log_tangent=-np.log1p(-frac) * tangent[q],
                        predicted=predicted[q],
                        measured=measured[q],
                    )
                )
    summary = [
        dict(
            i=j,
            request=k,
            n=len(labels),
            score=v[k],
            serial_top=int(ref[k].argmax()),
            top=int(z["logits"][k].argmax()),
            mismatch=int(ref[k].argmax() != z["logits"][k].argmax()),
            max_logit=disparity[k],
            repeat=err,
            **log,
        )
        for k in range(3)
    ]
    print(
        j,
        len(keep),
        float(disparity.max()),
        sum(u["mismatch"] for u in summary),
        round(clock() - t, 2),
        flush=True,
    )
    return keep, summary


def run():
    net, _ = loaded()
    rows = collect("fit")
    observations = []
    summaries = []
    for j in range(SAMPLE):
        obs, short = audit(net, rows[j], j)
        observations.extend(obs)
        summaries.extend(short)
    table("interventions", observations)
    table("forward", summaries)


if __name__ == "__main__":
    run()
