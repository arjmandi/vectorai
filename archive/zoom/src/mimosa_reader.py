"""Independent per-window reader. The forward function has no access to the labels."""

from time import perf_counter as clock

import numpy as np

from .data import CACHE
from .guten import check
from .mimosa import LIMIT
from .mimosa_teach import DEPTHS, WIDTH, P
from .sumac_data import table
from .tulip import digest

BATCH = 8
ERROR = 0.003


def model(eager=False):
    import torch
    from transformers import BertForQuestionAnswering

    torch.set_num_threads(1)
    home = CACHE / "reader"
    for key, f in (("config", "config.json"), ("weights", "model.safetensors")):
        check({r[key] for r in table("tamarind_inputs")} == {digest(home / f)})
    kind = "eager" if eager else "sdpa"
    m = BertForQuestionAnswering.from_pretrained(
        home, local_files_only=True, dtype=torch.float32, attn_implementation=kind
    ).eval()
    check(not m.training and m.config._attn_implementation == kind)
    check(m.bert.config.hidden_size == WIDTH and len(m.bert.encoder.layer) == max(DEPTHS))
    return m


def batches(data):
    ids = np.argsort(data.size, kind="stable")
    for a in range(0, len(ids), BATCH):
        i = ids[a : a + BATCH]
        yield i, min(LIMIT, int(data.size[i].max() + 7) // 8 * 8)


def gather(data, i):
    # Output ordering agrees with the order of requested calls, not their addresses.
    cuts = np.column_stack([data.words[i], data.words[i + 1]])
    at = np.concatenate([np.arange(a, b) for a, b in cuts])
    first, last = data.positions[at].astype("i8").T
    owner = np.repeat(np.arange(len(i)), np.diff(cuts, axis=1).ravel())
    return at, owner, first, last


def forward(net, ids, types, index, replace=0):
    import torch

    _, b, u, v = index
    use = ids != 0
    check((u <= v).all() and (u > 0).all() and (v < use.sum(1)[b] - 1).all())
    check((types[b, u] == 1).all() and (types[b, v] == 1).all())
    with torch.inference_mode():
        out = net(
            input_ids=torch.from_numpy(np.where(use, ids, replace)).long(),
            token_type_ids=torch.from_numpy(types).long(),
            attention_mask=torch.from_numpy(use).long(),
            output_hidden_states=True,
            return_dict=True,
        )
        a = out.start_logits.numpy()
        z = out.end_logits.numpy()
        scores = np.column_stack([a[b, u] - a[b, 0], z[b, v] - z[b, 0]])
        hidden = []
        for k in DEPTHS:
            x = out.hidden_states[k].numpy()
            hidden.append((x[b, u] + x[b, v]) * np.float32(0.5))
        h = np.stack(hidden)
        check(np.isfinite(h).all() and np.isfinite(scores).all())
        return h, scores


def probe(net, ref, data):
    groups = list(batches(data))
    rows = []
    for start in (0, len(groups) // 2, len(groups) - 1):
        ids, width = groups[start]
        choice = ids[:3]
        x, t = data.inputs(choice, width)
        idx = gather(data, choice)
        begin = clock()
        first = forward(net, x, t, idx)
        elapsed = clock() - begin
        changed = x.copy()
        changed[1:] = np.where(changed[1:] > 0, 100, 0)
        edited = forward(net, changed, t, idx)
        n = data.words[choice[0] + 1] - data.words[choice[0]]
        subset = [
            forward(net, *data.inputs([i], data.size[i]), gather(data, np.array([i])))
            for i in choice
        ]
        single = np.concatenate([a for a, _ in subset], axis=1), np.vstack([b for _, b in subset])
        for method, observed in (
            ("repeat", forward(net, x, t, idx)),
            ("eager", forward(ref, x, t, idx)),
            ("padding", forward(net, x, t, idx, 100)),
            ("single", single),
            ("neighbor", edited),
        ):
            h, z = first
            g, y = observed
            stop = n if method == "neighbor" else len(y)
            states = abs(h[:, :stop] - g[:, :stop]).max((1, 2))
            error = abs(z[:stop] - y[:stop]).max()
            value = max(max(states), error)
            check(
                value < ERROR and (method not in ("repeat", "neighbor") or value == 0),
                f"{method} drift {value}",
            )
            rows.append(
                dict(
                    group=start,
                    mode=method,
                    words=stop,
                    rows=len(x),
                    width=width,
                    active=int((x != 0).sum()),
                    h6=states[0],
                    h9=states[1],
                    h12=states[2],
                    logits=error,
                    maximum=value,
                    seconds=elapsed,
                )
            )
    return rows


def consume(net, data, emit):
    seen = np.zeros(len(data.positions), "i")
    paid = padded = calls = 0
    start = clock()
    for i, w in batches(data):
        x, t = data.inputs(i, w)
        idx = gather(data, i)
        h, s = forward(net, x, t, idx)
        np.add.at(seen, idx[0], 1)
        emit(idx[0], h, s)
        paid += int((x != 0).sum())
        padded += x.size
        calls += 1
    check(
        np.all(seen == 1)
        and paid == len(data.ids)
        and calls == (len(data.meta) + BATCH - 1) // BATCH
    )
    return dict(
        words=len(seen),
        windows=len(data.meta),
        active=paid,
        padded=padded,
        calls=calls,
        seconds=clock() - start,
    )


def accumulate(net, data, targets):
    size = len(DEPTHS)
    moment = np.zeros((size, WIDTH + 1, WIDTH + 1))
    cross = np.zeros((size, WIDTH + 1, 2 * P))
    check(targets.shape == (len(data.positions), 2 * P))

    def emit(at, h, s):
        x = np.ones((len(at), WIDTH + 1))
        for j, hidden in enumerate(h):
            x[:, :-1] = hidden
            moment[j] += x.T @ x
            cross[j] += x.T @ targets[at]

    bill = consume(net, data, emit)
    check(
        np.all(moment[:, -1, -1] == len(targets))
        and np.allclose(cross[:, -1], targets.sum(0), atol=1e-8, rtol=0)
    )
    return dict(moment=moment, cross=cross), bill


def project(net, data, beta):
    values = np.empty((len(data.positions), len(DEPTHS) * P * 2 + 2), dtype="f2")
    check(beta.shape == (len(DEPTHS), WIDTH + 1, 2 * P))
    peak = np.zeros(2)

    def emit(at, h, s):
        z = h.astype("d") @ beta[:, :-1] + beta[:, None, -1]
        z = np.column_stack([z.transpose(1, 0, 2).reshape(len(at), -1), s])
        values[at] = z
        delta = abs(z - values[at])
        peak[:] = np.maximum(peak, [delta[:, :-2].max(), delta[:, -2:].max()])

    bill = consume(net, data, emit)
    check(np.isfinite(values).all())
    return values, dict(**bill, projection_rounding=peak[0], logit_rounding=peak[1])
