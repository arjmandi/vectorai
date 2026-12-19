"""Shared frozen reader. Only the estimated states and fresh questions enter predictions."""

import numpy as np


def norm(v):
    return v / np.maximum(1e-10, np.linalg.norm(v, axis=-1, keepdims=True))


def inverse(h, p):
    return h @ p["inverse"] + p["position"][np.arange(len(h)) % len(p["position"])]


def starts(n, span=320, stride=240):
    if n <= span:
        return [0]
    return [*range(0, n - span, stride), n - span]


def best(a, b, width=32):
    # Evaluate all contiguous spans of 1..width within the window, in one pass.
    j = np.arange(len(a))[:, None] + np.arange(min(width, len(a)))
    logits = a[:, None] + np.where(j < len(b), b[j.clip(max=len(b) - 1)], -np.inf)
    i, k = np.unravel_index(logits.argmax(), logits.shape)
    return int(i), int(i + k + 1), float(logits[i, k])


class Reader:
    def __init__(self, model, bank, tok):
        self.model = model
        self.bank = bank
        self.tok = tok
        self.vec = model.bert.embeddings.word_embeddings.weight.detach().numpy()
        self.center = self.vec[999:].mean(0)
        self.dict = norm(self.vec - self.center)
        # Exclude reserved model control symbols at output.
        self.dict[:999] = 0

    def labels(self, inputs):
        z = norm(inputs - self.center)
        return np.concatenate(
            [(z[i : i + 256] @ self.dict.T).argmax(1) for i in range(0, len(z), 256)]
        )

    def coordinates(self, x, queries):
        import torch

        if not len(queries):
            return np.empty((0, 2), int)
        spans = []
        for i, q in enumerate(queries):
            prompt = self.tok.encode(q, add_special_tokens=False).ids[:189]
            first = self.vec[[101, *prompt, 102]]
            for a in starts(len(x)):
                v = x[a : a + 320]
                full = np.concatenate([first, v, self.vec[[102]]])
                spans.append((i, a, len(first), len(v), full))
        results = [(-np.inf, -1, -1)] * len(queries)
        with torch.inference_mode():
            for begin in range(0, len(spans), 10):
                items = spans[begin : begin + 10]
                size = max(len(t[-1]) for t in items)
                assert size <= 512
                batch = np.zeros((len(items), size, x.shape[1]), np.float32)
                seg = np.zeros((len(items), size), dtype=np.int64)
                mask = np.zeros_like(seg)
                for k, (_, _, start, _, emb) in enumerate(items):
                    batch[k, : len(emb)] = emb
                    seg[k, start : len(emb)] = 1
                    mask[k, : len(emb)] = 1
                res = self.model(
                    inputs_embeds=torch.from_numpy(batch),
                    token_type_ids=torch.from_numpy(seg),
                    attention_mask=torch.from_numpy(mask),
                )
                left, right = res.start_logits.numpy(), res.end_logits.numpy()
                for k, (i, a, st, count, _) in enumerate(items):
                    u, v, score = best(left[k, st : st + count], right[k, st : st + count])
                    score -= float(left[k, 0] + right[k, 0])
                    if score > results[i][0]:
                        results[i] = (score, a + u, a + v)
        return np.asarray([t[1:] for t in results], int)

    def answer(self, h, questions):
        x = inverse(h, self.bank)
        return self.labels(x), self.coordinates(x, questions)
