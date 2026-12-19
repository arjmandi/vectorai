"""Exact T5 forced alternatives via a tree of shared histories. Local gates are diagnostic only."""

from dataclasses import dataclass

import numpy as np

from .guten import check


@dataclass(frozen=True)
class Tree:
    labels: tuple
    states: tuple
    sources: tuple
    attention: np.ndarray
    positions: np.ndarray
    tokens: np.ndarray

    @classmethod
    def make(cls, targets):
        labels = tuple(map(tuple, targets))
        check(len(labels) == len(set(labels)) >= 2)
        check(all(len(t) > 1 and t[-1] == 1 and min(t[:-1]) >= 2 for t in labels))
        states = tuple(dict.fromkeys(t[:j] for t in labels for j in range(len(t))))
        sources = tuple(tuple(states.index(t[:j]) for j in range(len(t))) for t in labels)
        mask = np.array([[p[: len(q)] == q for q in states] for p in states])
        pos = np.asarray(list(map(len, states)), dtype="i8")
        check(np.all(mask.sum(1) == pos + 1) and states[0] == ())
        return cls(
            labels,
            states,
            sources,
            mask,
            pos,
            np.asarray([x[-1] if x else 0 for x in states], dtype="i8"),
        )


def observation(block, norm, projection, residual, message, diagnose):
    import torch

    scale = torch.tensor([0.0, 0.5, 1.0, 1.0 - 1 / 64, 1.0 + 1 / 64, 1.0 - 1 / 128, 1.0 + 1 / 128])

    def read(x):
        return torch.nn.functional.linear(norm(block(x)), projection)

    logits = read(residual[:, None] + scale[None, :, None] * message[:, None])
    coarse = (logits[:, 4] - logits[:, 3]) * 32
    fine = (logits[:, 6] - logits[:, 5]) * 64
    exact = None
    if diagnose:
        with torch.enable_grad():
            s = torch.ones((len(residual), 1), requires_grad=True)
            out = read(residual + message * s)
            gradients = [
                torch.autograd.grad(x.sum(), s, retain_graph=True)[0] for x in out.unbind(1)
            ]
            exact = torch.cat(gradients, 1).detach()
    return torch.cat([logits[:, :3], coarse[:, None], fine[:, None]], 1), exact


def evaluate(net, x, tree, first, diagnose=False):
    import torch

    from .magnolia_device import heads, merge

    check(len(first) == 3 and x.ndim == 2 and len(x) > 0)
    check(not net.config.tie_word_embeddings and net.config.decoder_start_token_id == 0)
    with torch.no_grad():
        dec = net.decoder
        visible = x.ne(0)
        check(bool(visible[:, 0].all()) and not bool((~visible[:, :-1] & visible[:, 1:]).any()))
        memory = net.encoder(input_ids=x, attention_mask=visible).last_hidden_state
        ids = torch.as_tensor(tree.tokens).expand(len(x), -1)
        h = dec.embed_tokens(ids)
        pos = torch.as_tensor(tree.positions)
        n = int(pos.max()) + 1
        raw = dec.block[0].layer[0].SelfAttention.compute_bias(n, n)
        bias = raw[:, :, pos[:, None], pos[None, :]]
        deny = ~torch.as_tensor(tree.attention)
        bias = bias.masked_fill(deny, -torch.inf)
        projection = net.lm_head.weight[list(first)]
        history = []
        analytic = []
        for layer in dec.block:
            sa, ca, ff = layer.layer
            a = sa.SelfAttention
            v = sa.layer_norm(h)
            score = heads(a.q(v)) @ heads(a.k(v)).transpose(-2, -1)
            p = (score + bias).softmax(-1)
            check(bool((p * deny == 0).all()))
            h = h + a.o(merge(p @ heads(a.v(v))))
            z = ca.EncDecAttention
            r = heads(z.q(ca.layer_norm(h))) @ heads(z.k(memory)).transpose(-2, -1)
            q = r.masked_fill(~visible[:, None, None, :], -torch.inf).softmax(-1)
            value = z.o(merge(q @ heads(z.v(memory))))
            local, ad = observation(
                ff, dec.final_layer_norm, projection, h[:, 0], value[:, 0], diagnose
            )
            history.append(local)
            if ad is not None:
                analytic.append(ad)
            h = ff(h + value)
        final = dec.final_layer_norm(h)
        logits = net.lm_head(final)
        y = logits.log_softmax(-1)
        rows = []
        for target, source in zip(tree.labels, tree.sources, strict=True):
            c = y[:, list(source), list(target)]
            rows.append(torch.stack([c.double().sum(1), c[:, 0].double()], 1))
        reply = torch.stack(rows, 1)
        layers = torch.stack(history, 1)
        root = final[:, 0].half()
        check(bool(reply.isfinite().all() and layers.isfinite().all() and root.isfinite().all()))
        gap = float((logits[:, 0, list(first)] - layers[:, -1, 2, :]).abs().max())
        err = float((layers[:, :, 3] - layers[:, :, 4]).abs().max())
        data = dict(logp=reply.numpy(), channels=layers.numpy(), root=root.numpy())
        if diagnose:
            data["exact"] = torch.stack(analytic, 1).numpy()
        return data, dict(gap=gap, step=err)


def batch(net, inputs, tree, first, diagnose=False):
    import torch

    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v) for v in inputs], batch_first=True, padding_value=0
    )
    return evaluate(net, x, tree, first, diagnose)
