"""Independent batched readout for the public nlpai-lab/LEAN-base sentence filter.

The reference scorer and packing specification are at
https://github.com/dltmddbs100/LEAN/tree/b7993885c7c6421451df610ce7be87e23f2c621c/src
See experiments.finish_parity for a check against the upstream implementation.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Request:
    tokens: list
    owner: list
    count: int
    cut: bool


def pack(query, sentences, begin, end, limit=512):
    if not sentences or not query or limit < 4 or any(not v for v in sentences):
        raise ValueError("Check input to sentence filter")
    flat = [begin, *query, end]
    owner = [-1] * len(flat)
    shortened = False
    for i, words in enumerate(sentences):
        left = limit - len(flat)
        if left <= 0:
            shortened = True
            break
        shortened |= len(words) + 1 > left
        size = min(len(words), max(1, left - 1))
        flat.extend(words[:size])
        owner.extend([i] * size)
        if len(flat) < limit:
            flat.append(end)
            owner.append(-1)
    return Request(flat[:limit], owner[:limit], len(sentences), shortened)


def padded(items, padding, force=0):
    longest = max(len(r.tokens) for r in items)
    n = force or longest
    if n < longest or n > 512:
        raise ValueError("Padding cannot remove tokens")
    tokens = np.full((len(items), n), padding, "i8")
    mask = np.zeros_like(tokens)
    owner = np.full_like(tokens, -1)
    for i, r in enumerate(items):
        k = len(r.tokens)
        tokens[i, :k] = r.tokens
        mask[i, :k] = 1
        owner[i, :k] = r.owner
    return tokens, mask, owner


def batches(sizes, batch=16):
    if not 1 <= batch <= 64:
        raise ValueError("Invalid batch")
    order = np.argsort(sizes, kind="stable")
    for start in range(0, len(order), batch):
        yield order[start : start + batch]


class Compressor:
    def __init__(self, path):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.t = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            attn_implementation="sdpa",
        ).eval()

        def tensors(name):
            return torch.load(path / name, weights_only=True, map_location="cpu")

        p = tensors("pooling_head.pt")
        c = tensors("classifier.pt")
        self.probe = p["attn_query"]
        self.mix = p["out_proj.weight"]
        self.weights, self.bias = c["weight"], c["bias"]
        if (
            self.probe.shape != (8, 96)
            or self.mix.shape != (768, 768)
            or self.weights.shape != (2, 768)
        ):
            raise ValueError("Unexpected checkpoint")

    def tokens(self, texts):
        return self.t(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]

    def inputs(self, query_ids, sentences):
        return pack(query_ids, sentences, self.t.cls_token_id, self.t.sep_token_id)

    def evaluate(self, items, force=0):
        """Stable grouped softmax over the tokens of each sentence, independently per head."""
        import torch

        m = max(r.count for r in items)
        array = padded(items, self.t.pad_token_id, force)
        words, mask, owner = (torch.from_numpy(a) for a in array)
        with torch.inference_mode():
            data = self.model(input_ids=words, attention_mask=mask).last_hidden_state
            # One extra, discarded group collects query, padding and special tokens.
            b, n, _ = data.shape
            h = data.reshape(b, n, 8, 96)
            scores = (h * self.probe).sum(-1) * (96**-0.5)
            idx = (owner + 1).unsqueeze(-1).expand(-1, -1, 8)
            peak = torch.full((b, m + 1, 8), -torch.inf)
            peak.scatter_reduce_(1, idx, scores, reduce="amax")
            power = (scores - peak.gather(1, idx)).exp()
            den = torch.zeros_like(peak).scatter_add_(1, idx, power)
            scale = power / den.gather(1, idx)
            w = (scale.unsqueeze(-1) * h).reshape(b, n, 768)
            out = torch.zeros((b, m + 1, 768)).scatter_add_(1, idx[:, :, :1].expand(-1, -1, 768), w)
            hidden = torch.nn.functional.linear(out[:, 1:, :], self.mix)
            logits = torch.nn.functional.linear(hidden, self.weights, self.bias).numpy()
        if not np.isfinite(logits).all():
            raise ArithmeticError("Nonfinite sentence score")
        return [v[: r.count].copy() for v, r in zip(logits, items, strict=True)], words.numel()
