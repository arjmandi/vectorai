"""Use the original transformer interpreter. Export only the two shared V lookup tables."""

import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from carriers import sample  # noqa: E402


@torch.inference_mode()
def project(enc, context, rows, cols, targets):
    output = np.empty((len(targets), 384), np.float64)
    for a in range(0, len(context), 32):
        block = context[a : a + 32]
        z = np.empty((len(block), 2 + context.shape[1]), np.int64)
        z[:, 0], z[:, -1] = enc.tok.cls_token_id, enc.tok.sep_token_id
        z[:, 1:-1] = block
        ids = torch.from_numpy(z)
        v = enc.model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
        layer = v.hidden_states[-2]
        which = slice(np.searchsorted(rows, a), np.searchsorted(rows, a + len(block)))
        r = rows[which] - a
        c = cols[which] + 1
        check = targets[which]
        np.testing.assert_array_equal(z[r, c], check)
        x = enc.layer.value(layer)[r, c].numpy().astype(np.float16).astype(np.float64)
        output[check] = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-15)
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite projection")
    return output


def main():
    old, home, results = map(Path, sys.argv[1:4])
    sys.path.insert(0, str(old))
    from src.encoder import Encoder

    torch.set_num_threads(1)
    enc = Encoder()
    n = len(enc.vocab)
    stream = np.concatenate([np.load(old / "tmp" / f"{b}-ids.npy") for b in ("wild", "glass")])
    home.mkdir(exist_ok=True, parents=True)
    records = []

    def measure(case, payload):
        ctx, rows, cols, idx = payload
        np.testing.assert_array_equal(np.sort(idx), np.arange(n))
        t = time.perf_counter()
        values = project(enc, ctx, rows, cols, idx)
        elapsed = time.perf_counter() - t
        records.append(
            dict(
                setting=case,
                inputs=len(ctx),
                interior=ctx.size,
                total=ctx.size + 2 * len(ctx),
                types=n,
                matrix=hashlib.sha256(ctx).hexdigest(),
                outputs=hashlib.sha256(values).hexdigest(),
                seconds=elapsed,
            )
        )
        print(case, n, len(ctx), records[-1]["total"], round(elapsed, 3), flush=True)
        return values

    idx = np.arange(n)
    only = measure("isolated", (idx[:, None], idx, np.zeros_like(idx), idx))
    np.save(home / "isolated.npy", only.astype("<f4"))
    total = np.zeros_like(only)
    for j, payload in enumerate(sample(stream, n)):
        total += measure("block" + str(j), payload)
    avg = total / 8
    if np.max(np.linalg.norm(avg, axis=1)) > 1 + 1e-10:
        raise ArithmeticError("Mean has excess norm")
    np.save(home / "carried.npy", avg.astype("<f4"))
    with (results / "carriers_encoding.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
