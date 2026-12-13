"""Warm in-memory timings with identical NumPy slabs and fixed CPU settings."""

import platform
import time

import numpy as np
import torch

from src.attention_flow import lookup, read_head
from src.encoder import Encoder
from src.field import (
    WEIGHTS,
    analytic,
    basis,
    exact_coeff,
    exact_root,
    generate,
    load,
    regress,
    solve_grid,
)
from src.memory import get_level
from src.reader import Reader

from .common import BOOKS, OUT, TMP, dump, labels, token, write


def bench(f, reps):
    f()
    samples = []
    for _ in range(reps):
        begin = time.perf_counter_ns()
        y = f()
        samples.append((time.perf_counter_ns() - begin) * 1e-6)
    return y, dict(
        reps=reps,
        ms_median=float(np.median(samples)),
        ms_q25=float(np.quantile(samples, 0.25)),
        ms_q75=float(np.quantile(samples, 0.75)),
    )


def grid_task(bias, r, model, reg, mode):
    if mode == "analytic":
        x = np.linspace(-1, 1, r, dtype="f")
    else:
        coeff = {
            "DDIM": lambda: generate(model, bias),
            "regression": lambda: regress(reg, bias),
            "Chebyshev": lambda: exact_coeff(bias),
        }[mode]()
        base = basis(r)
    block = max(1, 4_194_304 // r)
    result = []
    for i in range(0, len(bias), block):
        if mode == "analytic":
            velocity = analytic(bias[i : i + block, None, :], x)
        else:
            velocity = coeff[i : i + block] @ base
        result.append(solve_grid(velocity))
        del velocity
    return np.concatenate(result)


def main():
    torch.set_num_threads(4)
    model = load()
    reg = load(OUT / "regression.npz")
    enc = Encoder()
    lookup(33, True)
    rec = []

    def record(task, method, f, n=21, r=0, ref=None):
        y, d = bench(f, n)
        mae = float(abs(y - ref).mean()) if ref is not None else ""
        rec.append(dict(book=book, task=task, method=method, nodes=r, mae=mae, **d))
        print(book, task, method, r, round(d["ms_median"], 4), mae, flush=True)
        return y

    for book in BOOKS:
        m = get_level(book)
        questions = labels(book)
        raw = np.load(TMP / f"{book}-questions.npz")["hidden"]
        q = raw[0]
        s, b = m.params(q)
        truth = exact_root(b)
        record("question", "encoder", lambda text=questions[0]["question"]: enc.question(text))
        record("prepare", "biases", lambda m=m, q=q: m.params(q), 100)
        record("rank", "weighted", lambda b=b: np.argsort(-(b @ WEIGHTS)), 100)
        record("rank", "dot", lambda s=s: np.argsort(-s), 100)
        record("solve", "no_grid_8", lambda b=b: exact_root(b, 8), 60, ref=truth)
        record("solve", "no_grid_16", lambda b=b: exact_root(b, 16), 60, ref=truth)
        record("solve", "no_grid_24", lambda b=b: exact_root(b), 60, ref=truth)
        for r in (9, 33, 257, 4097, 65537):
            for mode in ["analytic", "DDIM", "regression", "Chebyshev"]:
                record(
                    "solve",
                    mode,
                    lambda r=r, mode=mode, b=b: grid_task(b, r, model, reg, mode),
                    5 if r >= 4097 else 21,
                    r,
                    truth,
                )
        for channel in ["latent", "lexical", "exact"]:
            rd = Reader(book, channel)
            record("three_passages_warm", channel, lambda rd=rd, q=q: rd.read(q), 9)
            # Separately count uncached coefficient and symbol reads after the Python imports.
            record(
                "three_passages_reload",
                channel,
                lambda channel=channel, q=q, book=book: Reader(book, channel).read(q),
                5,
            )
        for f in ("projected", "weighted", "gradient_exact", "diffusion", "attention"):
            rd = Reader(book, "exact")
            record("rank_end_to_end", f, lambda f=f, rd=rd, q=q: rd.read(q, method=f), 20)
        qs, keys, values = [np.asarray(token(book, f)[:, :32], "f") for f in ["q", "k", "v"]]
        qs = qs[np.random.default_rng(550).choice(len(qs), 256, replace=False)].copy()
        counts = np.ones(len(keys), dtype="f")
        for n in (1, 256):
            sample = qs[:n]
            ref = record(
                f"head_{n}",
                "full",
                lambda sample=sample, keys=keys, values=values, counts=counts: read_head(
                    sample, keys, values, counts, mode="softmax"
                ),
                9 if n > 1 else 21,
            )
            for k in (64, 512, 4096):
                with np.load(OUT / f"{book}-head-{k}.npz") as data:
                    memo = dict(data)
                for mode in ("softmax", "ddim"):
                    record(
                        f"head_{n}",
                        f"{k}_{mode}",
                        lambda mode=mode, memo=memo, sample=sample: read_head(
                            sample, **memo, r=33, mode=mode
                        ),
                        11 if n > 1 else 21,
                        ref=ref,
                    )
        write("timing", rec)
    dump(
        "machine",
        dict(
            system=platform.system(),
            machine=platform.machine(),
            version=platform.release(),
            python=platform.python_version(),
            torch=torch.__version__,
            threads=torch.get_num_threads(),
            numpy=np.__version__,
        ),
    )


if __name__ == "__main__":
    main()
