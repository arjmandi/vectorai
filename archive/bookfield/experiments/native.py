"""A direct route from ordered Q,K,V through learned softmax fields to native AV and decoded WordPieces."""

import numpy as np
import torch

from src.attention_flow import probability
from src.encoder import TRAIN, Encoder
from src.memory import unit
from src.reader import predict

from .common import BOOKS, TMP, passages, token, write
from .inversion import apply, fit


def pack4(x):
    factor = np.maximum(np.abs(x).max(-1, keepdims=True), 1e-6) / 7
    u = (np.clip(np.rint(x / factor), -7, 7) + 7).astype(np.uint8)
    return u[..., ::2] | (u[..., 1::2] << 4), factor.astype("f2")


def unpack4(code, factor):
    u = np.stack((code & 15, code >> 4), axis=-1).reshape(*code.shape[:-1], 32)
    return (u.astype("f") - 7) * factor.astype("f")


@torch.inference_mode()
def encode(enc, b):
    # Re-encode once to include the special keys on which the native head depends.
    raw = passages(b)
    rows = []
    lengths = []
    for i in range(0, len(raw), 24):
        inp = enc.tok([r["text"] for r in raw[i : i + 24]], padding=True, return_tensors="pt")
        mask = inp.attention_mask.bool()
        lengths += mask.sum(1).tolist()
        pre = enc.model(**inp, output_hidden_states=True).hidden_states[-2]
        qkv = torch.stack(
            [proj(pre)[mask] for proj in (enc.layer.query, enc.layer.key, enc.layer.value)]
        )
        rows.append(qkv.view(3, -1, 12, 32).numpy())
    all_rows = np.concatenate(rows, 1)
    code, factor = pack4(all_rows)
    np.savez(
        TMP / f"{b}-qkv.npz",
        code=code,
        factor=factor,
        offsets=np.r_[0, np.cumsum(lengths)].astype("<u4"),
    )
    return all_rows


def solve(qkv, offsets, mode, r=33):
    # All twelve heads. Each call only sees the supplied equation array.
    parts = []
    count = 0
    clipped = 0
    largest = 0.0
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        q, k, v = qkv[:, lo:hi].transpose(0, 2, 1, 3)
        score = q[:, 1:-1] @ k.transpose(0, 2, 1) / np.float32(np.sqrt(32.0))
        gap = score.max(-1, keepdims=True) - score
        count += gap.size
        clipped += int((gap > 32).sum())
        largest = max(largest, float(gap.max()))
        a = probability(score, r, mode)
        parts.append((a @ v).transpose(1, 0, 2).reshape(-1, 384).astype("f"))
    return np.concatenate(parts), count, clipped, largest


def main():
    torch.set_num_threads(3)
    enc = Encoder()
    vocab = unit(np.load(TMP / "vocab.npy"))
    train = np.concatenate([np.asarray(token(b, "context"), "f") for b in TRAIN])
    target = vocab[np.concatenate([token(b, "ids") for b in TRAIN])]
    mu = train.mean(0)
    sd = np.maximum(train.std(0), 0.00001)
    w = fit((train - mu) / sd, target)
    rows = []
    for b in BOOKS:
        ref = np.asarray(token(b, "context"), "f")
        ix = np.sort(np.random.default_rng(433).choice(len(ref), 2048, replace=False))
        y = token(b, "ids")[ix]
        full = encode(enc, b)
        path = TMP / f"{b}-qkv.npz"
        with np.load(path) as a:
            offsets = a["offsets"]
            quant = unpack4(a["code"], a["factor"])
        true = solve(full, offsets, "softmax")[0]
        print(b, len(ref), float(np.abs(true - ref).max()), flush=True)
        for key, x in [("full", full), ("int4", quant)]:
            direct = solve(x, offsets, "softmax")[0]
            for mode, r in [
                ("softmax", 0),
                ("ddim", 2),
                ("ddim", 5),
                ("ddim", 33),
                ("ddim", 129),
                ("grid", 33),
            ]:
                out, n, clipped, gap = solve(x, offsets, mode, r)
                pred = predict(apply((out[ix] - mu) / sd, w), vocab)
                rows.append(
                    dict(
                        book=b,
                        coding=key,
                        bytes=path.stat().st_size if key == "int4" else x.nbytes,
                        method=mode,
                        nodes=r,
                        positions=len(out),
                        scores=n,
                        clipped=clipped,
                        maxgap=gap,
                        teacher_rel=np.linalg.norm(out - true) / np.linalg.norm(true),
                        solve_rel=np.linalg.norm(out - direct) / np.linalg.norm(direct),
                        checked=len(ix),
                        correct=int(sum(pred == y)),
                    )
                )
                print(b, key, mode, r, rows[-1]["correct"], rows[-1]["teacher_rel"], flush=True)
            write("native", rows)
        del full, quant


if __name__ == "__main__":
    main()
