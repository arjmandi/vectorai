"""Forward the public QA head on every window of a reconstructed sequence, in float32."""

import math

import mlx.core as mx
import numpy as np
from qa_head import best, starts

BATCH = 4


class Head:
    def __init__(self, model):
        if model.config.num_hidden_layers != 12 or model.config.hidden_size != 768:
            raise ValueError("Check the fixed QA architecture")
        mx.set_cache_limit(96 << 20)
        self.parameters = {k: mx.array(t.detach().numpy()) for k, t in model.named_parameters()}
        mx.eval(list(self.parameters.values()))
        self.eps = model.config.layer_norm_eps

    def linear(self, x, name):
        return mx.addmm(self.parameters[name + ".bias"], x, self.parameters[name + ".weight"].T)

    def norm(self, x, name):
        return mx.fast.layer_norm(
            x, self.parameters[name + ".weight"], self.parameters[name + ".bias"], self.eps
        )

    def logits(self, rows, mask):
        b, n = rows.shape
        data = mx.array(rows, dtype=mx.int32)
        pos = mx.array(np.cumsum(rows != 1, axis=1) * (rows != 1) + 1, dtype=mx.int32)
        key = "roberta.embeddings."
        x = self.parameters[key + "word_embeddings.weight"][data]
        x = x + self.parameters[key + "token_type_embeddings.weight"][0]
        x = x + self.parameters[key + "position_embeddings.weight"][pos]
        h = self.norm(x, key + "LayerNorm")
        bias = mx.array(np.where(mask, 0.0, -1.0e9).astype("f4"))[:, None, None, :]
        for j in range(12):
            p = f"roberta.encoder.layer.{j}."

            def heads(s, source=h, key=p):
                v = self.linear(source, key + "attention.self." + s)
                return v.reshape(b, n, 12, 64).transpose(0, 2, 1, 3)

            q, k, v = heads("query"), heads("key"), heads("value")
            u = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=bias)
            a = u.transpose(0, 2, 1, 3).reshape(b, n, 768)
            h = self.norm(
                h + self.linear(a, p + "attention.output.dense"), p + "attention.output.LayerNorm"
            )
            x = self.linear(h, p + "intermediate.dense")
            y = 0.5 * x * (1.0 + mx.erf(x / math.sqrt(2.0)))
            h = self.norm(h + self.linear(y, p + "output.dense"), p + "output.LayerNorm")
        y = self.linear(h, "qa_outputs")
        return np.asarray(y)

    def peak(self):
        return mx.get_peak_memory()

    def spans(self, tok, ids, questions):
        if not len(questions):
            return np.empty((0, 2), int)
        found = [(-np.inf, -1, -1)] * len(questions)
        for block, rows, mask in batches(tok, ids, questions):
            y = self.logits(rows, mask)
            if not np.all(np.isfinite(y)):
                raise ValueError("Nonfinite span logits")
            for i, (j, lo, begin, num, _) in enumerate(block):
                a, b = y[i, begin : begin + num].T
                x, z, val = best(a, b)
                score = val - float(y[i, 0, 0] + y[i, 0, 1])
                if score > found[j][0]:
                    found[j] = (score, x + lo, z + lo)
        return np.asarray([t[1:] for t in found], int)


def batches(tok, ids, questions):
    jobs = []
    for j, q in enumerate(questions):
        query = tok.encode(q, add_special_tokens=False).ids[:188]
        pre = [0, *query, 2, 2]
        for lo in starts(len(ids), 318, 238):
            body = ids[lo : lo + 318]
            jobs.append((j, lo, len(pre), len(body), [*pre, *body, 2]))
    for off in range(0, len(jobs), BATCH):
        block = jobs[off : off + BATCH]
        n = max(len(row[-1]) for row in block)
        if n > 512:
            raise ValueError("Excessive span window")
        rows = np.ones((len(block), n), int)
        mask = np.zeros_like(rows)
        for i, job in enumerate(block):
            rows[i, : len(job[-1])] = job[-1]
            mask[i, : len(job[-1])] = 1
        yield block, rows, mask
