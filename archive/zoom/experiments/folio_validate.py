"""Independent numerical checks of all layers, exact prefix addresses and templates."""

import argparse
import csv

import mlx.core as mx
import numpy as np

from src.folio_cache import Bank, compact, low_precision, prioritize, validate
from src.folio_data import CLOSE, FOLDER, HEAD, LETTERS, OPEN, REPLY, ROOT
from src.folio_fit import Fit
from src.folio_reader import calibrate, dense_reference, prefill, read, tokens


def check_tokens():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(FOLDER), local_files_only=True)
    template = (FOLDER / "chat_template.jinja").read_text()

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    if [encode(z) for z in LETTERS] != [[32], [33], [34], [35]]:
        raise ValueError("Check letter choices")
    for s in ("dust", "A\nB\nC", '"She’s here," Élise said.', ""):
        user = HEAD + s + "\n\nQuestion: One?\nA. Yes\nB. No\nC. Unknown\nD. Neither\n" + REPLY
        ids = tokenizer.apply_chat_template(
            [dict(role="user", content=user)],
            tokenize=True,
            add_generation_prompt=True,
            chat_template=template,
        )
        if ids != encode(OPEN + user + CLOSE):
            raise ValueError("Check prompt formatting")


def synthetic(dim):
    from mlx_lm.models.qwen3 import Model, ModelArgs

    a = ModelArgs(
        model_type="qwen3",
        hidden_size=128,
        num_hidden_layers=3,
        intermediate_size=192,
        num_attention_heads=8,
        rms_norm_eps=1.0e-6,
        vocab_size=256,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        rope_theta=5.0e6,
        head_dim=dim,
        tie_word_embeddings=True,
    )
    net = Model(a)
    net.eval()
    mx.eval(net.parameters())
    return net


def diff(a, b):
    return float(np.max(np.abs(np.asarray(a).astype(float) - np.asarray(b).astype(float))))


def repetition(bank):
    """Expand existing post-rotary entries with unequal multiplicities per head."""
    h, n = bank.key.shape[:2]
    base = np.array([1 + i % 3 for i in range(n)])
    times = np.stack([np.roll(base, i * 7) for i in range(h)])
    order = mx.array(np.array([np.repeat(np.arange(n), r) for r in times]), mx.int32)
    count = int(times[0].sum())
    echoed = [mx.take_along_axis(x, order[:, :, None], axis=1) for x in bank.arrays()]
    copied = Bank(count, *echoed)
    implicit = Bank(count, bank.key, bank.value, mx.log(mx.array(times, dtype=mx.float32)))
    return copied, implicit


def challenge(net, dim):
    rng = np.random.default_rng(358867)
    prefix = rng.integers(0, 256, 97).tolist()
    repeat = rng.integers(0, 256, 119).tolist()
    a = prefill(net, prefix, chunk=32)
    validate(a)
    before = [[np.array(t).copy() for t in b.arrays()] for b in a]
    q = calibrate(net, a, repeat, 48, chunk=32)
    reference = calibrate(net, a, repeat, 48, chunk=256)
    qry = max(diff(v, w) for v, w in zip(q, reference, strict=True))
    low = list(low_precision(a))
    literal = [Bank(b.offset, *b.unpack()) for b in low]
    wide, slim = map(list, zip(*(repetition(b) for b in a), strict=True))
    zero = [Bank(b.offset, b.key, b.value, mx.zeros(b.key.shape[:2], dtype=mx.float32)) for b in a]
    order = list(prioritize(a, "peak", q, 26))
    slope = list(compact(a, "peak", 24, Fit("slope"), order, q, 34))
    for banks in (low, wide, slim, zero, slope):
        validate(banks)
    rows = []
    for t in (1, 2, 7, 32, 63, 128):
        ask = rng.integers(0, 256, t).tolist()
        u = read(net, a, ask)
        v = dense_reference(net, a, ask)
        w = net(tokens(prefix + ask))[0, -1, 32:36]
        z = read(net, slope, ask)
        alt = [Bank(b.length, b.key, b.value, b.bias) for b in slope]
        x = read(net, alt, ask)
        again = read(net, slope, ask)
        item = dict(
            dim=dim,
            n=t,
            reference=diff(u, v),
            direct=diff(u, w),
            probe=qry,
            restore=diff(z, again),
            quant=diff(read(net, low, ask), read(net, literal, ask)),
            replicate=diff(read(net, wide, ask), read(net, slim, ask)),
            zero=diff(u, read(net, zero, ask)),
            wrong_offset=diff(z, x),
        )
        mx.eval(u, v, w, z, x, again)
        rows.append(item)
    for old, b in zip(before, a, strict=True):
        if any(diff(x, y) > 0 for x, y in zip(old, b.arrays(), strict=True)):
            raise ArithmeticError("History leaked into prefix")
    return rows


def certify(rows):
    for row in rows:
        a = [
            row[k]
            for k in ("reference", "direct", "probe", "restore", "quant", "replicate", "zero")
        ]
        if not np.all(np.isfinite(a)) or max(a) > 1.0e-3 or not row["wrong_offset"] > 1.0e-5:
            raise ArithmeticError(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=("cpu", "gpu"))
    args = parser.parse_args()
    mx.set_default_device(getattr(mx, args.device))
    mx.random.seed(398701)
    check_tokens()
    rows = [
        dict(device=args.device, **v) for dim in (64, 128) for v in challenge(synthetic(dim), dim)
    ]
    certify(rows)
    with (ROOT / f"results/folio_validate_{args.device}.csv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(
        args.device, len(rows), {k: max(r[k] for r in rows) for k in list(rows[0])[3:]}, flush=True
    )


if __name__ == "__main__":
    main()
