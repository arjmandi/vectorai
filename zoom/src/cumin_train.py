"""Frozen data schedule and endpoint-only adaptation for one supplied passage."""

import csv

import numpy as np

from .chervil import COST
from .cumin import HOME, TABLE
from .data import RESULTS
from .guten import check
from .tulip import digest

SEED = 801955
CAP = 3072
N = 24
BLOCK = 32 * N
WEIGHTS = HOME / "adapted.safetensors"


def read_rows(key):
    with (RESULTS / ("cumin_" + key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def arrays():
    check(digest(TABLE) == read_rows("inputs")[0]["sha"])
    with np.load(TABLE) as f:
        d = dict(f)
    ptr = d["ptr"]
    y = d["desc"]
    length = np.diff(ptr)
    check(len(ptr) == len(y) + 1 and ptr[-1] == len(d["ids"]))
    check(
        (length <= 256).all()
        and (y[:, 0] <= y[:, 1]).all()
        and (y[:, 1] <= y[:, 2]).all()
        and (y[:, 2] + 1 < length).all()
        and (y[:, 2] - y[:, 1] < COST).all()
    )
    check((y[:, 5] == 0).sum() == 49942 and (y[:, 5] == 1).sum() == 1499)
    return d


def batches(ids, length, train):
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(ids) if train else ids
    order = []
    for offset in range(0, len(ids), BLOCK):
        current = perm[offset : offset + BLOCK]
        current = current[np.argsort(length[current], kind="stable")]
        a = 0
        for b, j in enumerate(current):
            if (b - a + 1) * length[j] > CAP or b - a == N:
                order.append(current[a:b])
                a = b
        order.append(current[a:])
    if train:
        rng.shuffle(order)
    check(np.array_equal(np.sort(np.concatenate(order)), np.sort(ids)))
    check(all(0 < len(o) <= N and len(o) * length[o].max() <= CAP for o in order))
    return order


def tensors(d, subset):
    import torch

    ptr = d["ptr"]
    info = d["desc"][subset]
    length = ptr[subset + 1] - ptr[subset]
    j = np.arange(length.max())
    ids = np.zeros((len(subset), len(j)), np.int64)
    for k, i in enumerate(subset):
        ids[k, : length[k]] = d["ids"][ptr[i] : ptr[i + 1]]
    seen = j < length[:, None]
    side = (j >= info[:, 0, None]) & seen
    allowed = side & (j + 1 < length[:, None])
    labels = info[:, 1:3].astype("i8")
    check(allowed[np.arange(len(labels))[:, None], labels].all())
    return (
        dict(
            input_ids=torch.from_numpy(ids),
            token_type_ids=torch.from_numpy(side.astype("i8")),
            attention_mask=torch.from_numpy(seen.astype("i8")),
        ),
        torch.from_numpy(allowed),
        torch.from_numpy(labels),
    )


def peak(i, n):
    check(0 <= i < n)
    warm = max(1, int(0.08 * n))
    return 2.5e-5 * min((i + 1) / warm, (n - i) / max(1, n - warm + 1), 1.0)


def enroll(net):
    import torch

    train = []
    other = []
    for key, p in net.named_parameters():
        used = key.startswith("qa_outputs.") or (
            key.startswith("bert.encoder.layer.") and int(key.split(".")[3]) >= 2
        )
        p.requires_grad_(used)
        if used:
            (other if p.ndim == 1 else train).append(p)
    check(len(train) > 10 and len(other) > 10)
    opt = torch.optim.AdamW(
        [dict(params=train, weight_decay=0.01), dict(params=other, weight_decay=0.0)],
        lr=0.0,
        foreach=False,
    )
    return opt, train + other


def adjusted(net, kw, allowed):
    result = net(**kw)
    return (
        result.start_logits.masked_fill(~allowed, -1.0e8),
        result.end_logits.masked_fill(~allowed, -1.0e8),
    )


def losses(a, b, labels):
    from torch.nn.functional import cross_entropy

    return 0.5 * (cross_entropy(a, labels[:, 0]) + cross_entropy(b, labels[:, 1]))


def step(net, opt, params, d, subset, lr):
    import torch

    for g in opt.param_groups:
        g["lr"] = lr
    kw, allow, y = tensors(d, subset)
    opt.zero_grad(set_to_none=True)
    a, b = adjusted(net, kw, allow)
    loss = losses(a, b, y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()), float(norm), kw["input_ids"].numel()


def decode(a, b):
    # First start followed by shortest span on ties.
    n = a.shape[1]
    result = a[:, :, None] + np.lib.stride_tricks.sliding_window_view(
        np.pad(b, ((0, 0), (0, COST - 1)), constant_values=-np.inf), COST, axis=1
    )
    flat = result.reshape(len(a), n * COST).argmax(1)
    start, delta = np.divmod(flat, COST)
    return np.column_stack([start, start + delta])


def performance(pred, ref):
    left, right = pred.T
    i, j = ref.T
    exact = (left == i) & (right == j)
    hit = np.maximum(0, np.minimum(right, j) - np.maximum(left, i) + 1)
    f1 = 2 * hit / (right - left + j - i + 2)
    return np.column_stack([exact, f1, left == i, right == j])


def evaluate(net, d, checks):
    import torch

    net.eval()
    out = []
    with torch.inference_mode():
        for rows in checks:
            kw, visible, labels = tensors(d, rows)
            a, b = adjusted(net, kw, visible)
            pred = decode(a.numpy(), b.numpy())
            check(visible[np.arange(len(pred))[:, None], pred].all())
            out.append(np.column_stack([rows, pred, performance(pred, labels.numpy())]))
    x = np.vstack(out)
    net.train()
    return x[np.argsort(x[:, 0])]


def restore(net):
    from safetensors.torch import load_file

    check(digest(WEIGHTS) == read_rows("adaptation")[0]["sha"])
    w = load_file(WEIGHTS)
    missing, extra = net.load_state_dict(w, strict=False)
    check(
        not extra
        and all(
            key.startswith(("bert.encoder.layer.0.", "bert.encoder.layer.1.", "bert.embeddings."))
            for key in missing
        )
    )
    return net.eval()
