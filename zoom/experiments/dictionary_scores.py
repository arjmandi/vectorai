"""Read nominated text with the frozen small reviewer, independently of labels."""

import argparse
import json
import time

import numpy as np
import torch

from src.data import OUT

from .common import write
from .dictionary_data import FOLDER, STORE, read
from .dictionary_fit import score
from .hop_data import titles
from .race_data import encode, tokenizer
from .race_model import model, predict
from .volume_data import full


def path(j):
    return STORE / f"review-{j}.npz"


def settings():
    name = json.loads((FOLDER / "decision.json").read_bytes())["three"]["field"]
    candidate = json.loads((OUT / "race-readers.json").read_bytes())["selected"]["name"]
    return name, candidate


def review(t, net, j, name, candidate, smoke=False):
    a = time.perf_counter()
    x = full(j)
    ids = read(j, blocks=()).ids
    s = np.load(score(name, j))
    n = 2 if smoke else len(ids)
    assert len(x["questions"]) == len(ids) and ids.shape == s.shape
    sel = np.argsort(-s[:n], axis=1, kind="stable")[:, :64]
    selected = np.take_along_axis(ids[:n], sel, 1)
    pairs = [
        (q, x["docs"][k]) for q, row in zip(x["questions"][:n], selected, strict=True) for k in row
    ]
    b = time.perf_counter()
    tokens = encode(t, pairs)
    lengths = np.array(list(map(len, tokens)), "i").reshape(n, 64)
    c = time.perf_counter()
    values = predict(net, tokens).reshape(n, 64)
    d = time.perf_counter()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction")
    if not smoke:
        dst = path(j)
        tmp = dst.with_suffix(".temporary.npz")
        np.savez(tmp, values=values, tokens=lengths, ids=selected, sel=sel)
        tmp.replace(dst)
    return dict(
        name=name,
        reader=candidate,
        book=j,
        questions=n,
        pairs=n * 64,
        tokens=int(lengths.sum()),
        capped=int((lengths == 384).sum()),
        inputs=b - a,
        prepare=c - b,
        model=d - c,
        score_min=values.min(),
        score_max=values.max(),
        score_mean=values.mean(),
        score_std=values.std(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="+", choices=("smoke", "val", "train", "test"))
    args = p.parse_args()
    torch.set_num_threads(2)
    name, candidate = settings()
    base, ep = candidate.rsplit("-", 1)
    t = tokenizer()
    net = model(base, int(ep))
    for part in args.parts:
        rows = []
        for j in titles("val")[:1] if part == "smoke" else titles(part):
            r = review(t, net, j, name, candidate, part == "smoke")
            rows.append(r)
            print(part, j, r["tokens"], round(r["model"], 3), flush=True)
            if part != "smoke":
                write("dictionary_review_" + part, rows)
