"""Score shortlisted paragraphs using real 32M models. No outcome labels here."""

import argparse
import time

import numpy as np
import torch

from .common import write
from .hop_data import titles
from .race_data import BASE, HOME, Volume, encode, tokenizer
from .race_model import model, predict

OPTIONS = ["released-0", *[f"{a}-{b}" for b in (1, 2, 3) for a in ("direct", "survival")]]


def path(name, j):
    return HOME / f"{name}-scores-{j}.npz"


def score(t, net, j, spec, smoke=False):
    a = time.perf_counter()
    v = Volume(j)
    b = time.perf_counter()
    n = 2 if smoke else v.n
    pairs = v.pairs()[: 96 * n]
    tokens = encode(t, pairs)
    lengths = np.array(list(map(len, tokens)), "i").reshape(n, 96)
    c = time.perf_counter()
    values = predict(net, tokens).reshape(n, 96)
    d = time.perf_counter()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction")
    ids = v.selected[:n]
    diff = 0.0
    mae = 0.0
    direct = 0.0
    if spec == "released-0":
        with np.load(BASE / f"ettin-{j}.npz") as f:
            pos = v.sel[:n]
            inverse = np.argsort(pos, axis=1)[:, :32]

            def old(x):
                return np.take_along_axis(x, inverse, axis=1)

            assert np.array_equal(old(ids), f["ids"][:n])
            assert np.array_equal(old(lengths), f["tokens"][:n])
            err = np.abs(old(values) - f["scores"][:n])
            diff = float(err.max())
            mae = float(err.mean())
        sample = pairs[:12]
        net.max_seq_length = 384
        alt = net.predict(sample, show_progress_bar=False)
        direct = float(np.max(abs(alt - values[0, : len(sample)])))
        assert direct < 5.0e-5
    if not smoke:
        dst = path(spec, j)
        tmp = dst.with_suffix(".temporary.npz")
        np.savez(tmp, values=values, tokens=lengths, ids=ids)
        tmp.replace(dst)
    return dict(
        name=spec,
        book=j,
        questions=n,
        pairs=n * 96,
        tokens=int(lengths.sum()),
        capped=int((lengths == 384).sum()),
        inputs=b - a,
        prepare=c - b,
        model=d - c,
        score_min=values.min(),
        score_max=values.max(),
        score_mean=values.mean(),
        score_std=values.std(),
        direct_error=direct,
        mlx_max=diff,
        mlx_mean=mae,
    )


def run(specs, split, smoke):
    HOME.mkdir(exist_ok=True)
    t = tokenizer()
    for spec in specs:
        name, ep = spec.split("-")
        net = model(name, int(ep))
        data = []
        for j in titles(split)[:1] if smoke else titles(split):
            inf = score(t, net, j, spec, smoke)
            data.append(inf)
            if not smoke:
                write("race_scores_" + spec + "_" + split, data)
            print(
                spec,
                j,
                inf["tokens"],
                round(inf["model"], 3),
                round(float(inf["score_mean"]), 6),
                round(inf["mlx_max"], 6),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["val", "test"])
    p.add_argument("--models", nargs="+", choices=OPTIONS, default=OPTIONS)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    run(args.models, args.part, args.smoke)
