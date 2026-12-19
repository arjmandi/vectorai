"""Compare complete text alternatives with one T5 encoder pass per distinct prompt."""

from time import perf_counter as clock

import numpy as np

from .freesia import batches
from .guten import check


def encode(t, text):
    ids = tuple(t.encode(text, add_special_tokens=False).ids)
    check(len(ids) and min(ids) >= 2)
    return (*ids, 1)


def pack(t, requests):
    encoded = []
    labels = []
    seen = {}
    indices = []
    for row in requests:
        q = encode(t, row.prompt)
        words = tuple(encode(t, s) for s in row.options)
        check(len(words) >= 2 and len(set(words)) == len(words))
        if (q, words) not in seen:
            seen[q, words] = len(encoded)
            encoded.append(q)
            labels.append(words)
        indices.append(seen[q, words])
    return encoded, labels, np.array(indices, "i")


def run(net, inputs, targets, limit=16, slots=2560):
    """Calculate exact sequence likelihoods including EOS, without decoder padding terms."""
    import torch

    def pad(rows):
        return torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(t) for t in rows], batch_first=True, padding_value=0
        )

    check(len(inputs) == len(targets) > 0)
    width = len(targets[0])
    check(all(len(t) == width for t in targets))
    out = np.full((len(inputs), width, 2), np.nan, dtype=float)
    padded = steps = 0
    start = clock()
    with torch.inference_mode():
        for i in batches(inputs, limit, slots):
            steps += 1
            x = pad([inputs[j] for j in i])
            padded += x.numel()
            mask = x.ne(0)
            h = net.encoder(input_ids=x, attention_mask=mask).last_hidden_state
            y = pad([s for j in i for s in targets[j]])
            input_y = torch.zeros_like(y)
            input_y[:, 1:] = y[:, :-1]
            logits = net(
                encoder_outputs=(h.repeat_interleave(width, dim=0),),
                attention_mask=mask.repeat_interleave(width, dim=0),
                decoder_input_ids=input_y,
                use_cache=False,
            ).logits
            v = logits.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
            both = torch.stack([(v.double() * y.ne(0)).sum(1), v[:, 0].double()], dim=-1)
            out[i] = both.view(len(i), width, 2).numpy()
            del x, mask, h, y, logits, v, both
    check(
        np.isfinite(out).all() and (out <= 0).all() and (out[:, :, 0] <= out[:, :, 1] + 1e-8).all()
    )
    return out, dict(
        prompts=len(inputs),
        options=width,
        inputs=sum(map(len, inputs)),
        padded=padded,
        targets=sum(len(v) for row in targets for v in row),
        unknown=sum(q.count(2) for q in inputs),
        batches=steps,
        seconds=clock() - start,
    )


def naive(net, ids, alternatives):
    import torch

    v = []
    with torch.inference_mode():
        for t in alternatives:
            y = torch.tensor([t])
            reply = net(input_ids=torch.tensor([ids]), labels=y, use_cache=False)
            first = reply.logits[0, 0].log_softmax(-1)[t[0]]
            v.append([float(-reply.loss) * len(t), float(first)])
    return np.array(v)
