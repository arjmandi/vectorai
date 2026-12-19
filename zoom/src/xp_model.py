"""Two local inference paths for the fixed, two-head XLM-RoBERTa checkpoint."""

import math

import numpy as np

from .scope_pair import check
from .xp_data import FILE, PINS, M, check_asset
from .xp_tokens import CLS, MAXLEN, PAD, SEP

LEVELS = ("fp32", "fp16")
LIMITS = {"fp32": (0.01, 0.01, 0.001), "fp16": (0.10, 0.10, 0.01)}
THRESHOLDS = (0.1, 0.3)


def verified():
    for name, pin in PINS.items():
        check_asset(M / name, pin)


def pad(texts, width=None):
    if width is None:
        width = min(MAXLEN, (max(map(len, texts)) + 7) // 8 * 8)
    check(5 <= width <= MAXLEN and 0 < len(texts))
    out = np.full((len(texts), width), PAD, dtype="i4")
    for j, item in enumerate(texts):
        check(
            5 <= len(item) <= width
            and item[0] == CLS
            and item[-1] == SEP
            and not np.any(np.asarray(item) == PAD)
        )
        out[j, : len(item)] = item
    return out, out != PAD


def probes(panels):
    """Synthetic boundary tests and each panel's first, shortest and longest real sequence."""
    rng = np.random.default_rng(692142)
    for k in (63, 64, 65, 512, 513):
        rows = []
        for n in (k, k - 7, k // 2, 13):
            r = rng.integers(10, 250000, n, dtype=np.int32)
            r[0], r[n // 3], r[-1] = CLS, SEP, SEP
            rows.append(r)
        yield "boundary_" + str(k), pad(rows, k)
    for tag, a in panels.items():
        for label, j in (("first", 0), ("short", a.length.argmin()), ("long", a.length.argmax())):
            x = a.entry(j)[0]
            yield tag + "_" + label, pad([x])


def alternate(ids, mask):
    check(ids.shape == mask.shape and mask.dtype == np.bool_)
    check((ids[~mask] == PAD).all() and (ids[mask] != PAD).all())
    return np.where(mask, ids, 12769).astype(np.int32)


def positions(mask):
    return np.where(mask, 1 + np.cumsum(mask, axis=1), 1).astype("i4")


def posterior(logits):
    """Binary token classifier. Stable float32 softmax on the two logits."""
    check(logits.shape[-1] == 2 and np.isfinite(logits).all())
    scores = np.exp(logits.astype("f") - logits.astype("f").max(axis=-1, keepdims=True))
    return scores[..., 1] / scores.sum(axis=-1)


def flatten(answer, mask):
    a, b = answer
    check(a.shape == (len(mask),) and b.shape == (*mask.shape, 2))
    check(np.isfinite(a).all() and np.isfinite(b).all())
    return dict(rank=a, token=b[mask])


def compare(mode, out, second, change, ref):
    check(mode in LEVELS)
    check(all(np.array_equal(out[k], second[k]) for k in ("rank", "token")))
    z0 = posterior(out["token"])

    def measured(other):
        z = posterior(other["token"])
        check(all(out[k].shape == other[k].shape for k in ("rank", "token")))
        err = [float(np.max(abs(out[k] - other[k]))) for k in ("rank", "token")]
        return [*err, float(np.max(abs(z0 - z)))]

    diff = measured(ref)
    hidden = measured(change)
    check(np.isfinite(diff + hidden).all())
    result = {}
    for name, tol, dr, dh in zip(
        ("passage", "logit", "probability"), LIMITS[mode], diff, hidden, strict=True
    ):
        result[name] = dr
        result["mask_" + name] = dh
        result["pass_" + name] = int(dr <= tol and dh <= tol)
    base = posterior(ref["token"])
    alt = posterior(change["token"])
    for j, t in enumerate(THRESHOLDS):
        new = (z0 > t) != (base > t)
        result["flips_" + str(j)] = int(new.sum())
        result["masked_flips_" + str(j)] = int(((z0 > t) != (alt > t)).sum())
        result["closest_" + str(j)] = float(np.min(abs(base - t)))
        result["flip_margin_" + str(j)] = float(np.max(abs(base[new] - t), initial=0))
    result["pass_all"] = int(all(result["pass_" + k] for k in ("passage", "logit", "probability")))
    return result


class CPU:
    def __init__(self):
        import torch
        from safetensors import safe_open
        from transformers import XLMRobertaModel

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.model, info = XLMRobertaModel.from_pretrained(
            str(M),
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
            output_loading_info=True,
        )
        self.model.eval()
        keep = {k + "." + s for k in ("classifier", "token_classifier") for s in ("weight", "bias")}
        for k in ("missing_keys", "mismatched_keys", "error_msgs"):
            check(not info.get(k), k, info.get(k))
        check(set(info.get("unexpected_keys", ())) <= keep, info.get("unexpected_keys"))
        check(len(self.model.encoder.layer) == 24 and self.model.pooler is not None)
        with safe_open(str(M / FILE), framework="pt", device="cpu") as f:
            names = set(f.keys())
            check(names == {"roberta." + k for k in self.model.state_dict()} | keep)
            self.load = {k: f.get_tensor(k) for k in keep}

    def __call__(self, ids, mask):
        import torch

        def apply(x, k):
            return torch.nn.functional.linear(x, self.load[k + ".weight"], self.load[k + ".bias"])

        # Keep the longest probe feasible without materializing a very large 16-head score matrix.
        impl = "sdpa" if ids.shape[1] > 2048 else "eager"
        if self.model.config._attn_implementation != impl:
            self.model.set_attn_implementation(impl)
        with torch.inference_mode():
            result = self.model(
                input_ids=torch.tensor(ids, dtype=torch.long),
                attention_mask=torch.tensor(mask, dtype=torch.long),
                position_ids=torch.tensor(positions(mask), dtype=torch.long),
            )
            rank = apply(result.pooler_output, "classifier")
            token = apply(result.last_hidden_state, "token_classifier")
            return rank[:, 0].numpy(), token.numpy()


class Apple:
    def __init__(self, level):
        import mlx.core as mx

        from .net import Net

        check(level in LEVELS)
        self.net = net = Net("xprovence/model", dtype=mx.float32 if level == "fp32" else mx.float16)
        check(net.h == 16 and net.d == 64 and net.layers == 24 and net.pad == PAD)
        check(net.w["token_classifier.weight"].shape == (2, 1024))
        check(net.w["classifier.weight"].shape == (1, 1024))
        check(net.w["pooler.dense.weight"].shape == (1024, 1024))
        check(net.w["embeddings.position_embeddings.weight"].shape == (8194, 1024))
        check(net.w["embeddings.word_embeddings.weight"].shape == (250002, 1024))
        # All visible tokens are a left-aligned contiguous prefix. Their XLM-R position ids
        # start at two, just like RoBERTa. Trailing positions are never used as keys or output.
        net.name = "roberta"

    def __call__(self, ids, mask):
        import mlx.core as mx

        check(ids.shape == mask.shape and mask.dtype == np.bool_ and mask[:, 0].all())
        check(not ((~mask[:, :-1]) & mask[:, 1:]).any())
        net = self.net
        enc = net.forward(
            mx.array(ids), mx.zeros(ids.shape, dtype=mx.int32), mx.array(mask), raw=True
        )
        rank = net.linear(mx.tanh(net.linear(enc[:, 0], "pooler.dense")), "classifier")[:, 0]
        token = net.linear(enc, "token_classifier")
        rank, token = rank.astype(mx.float32), token.astype(mx.float32)
        mx.eval(rank, token)
        return np.asarray(rank), np.asarray(token)


def groups(a, max_tokens=6144, limit=16, max_area=4000000):
    """Deterministic batches, limiting total padded tokens and total score-matrix entries."""
    check(max_tokens > 0 and limit > 0 and max_area > 0)
    lengths = a.length
    order = np.argsort(lengths, kind="stable")
    i = 0
    while i < len(order):
        size = 1
        while size < min(limit, len(order) - i):
            w = min(MAXLEN, math.ceil(int(lengths[order[i + size]]) / 8) * 8)
            if w * (size + 1) > max_tokens or w * w * (size + 1) > max_area:
                break
            size += 1
        indices = order[i : i + size]
        ids, mask = pad([a.ids[a.ptr[j] : a.ptr[j + 1]] for j in indices])
        yield indices, ids, mask
        i += size
