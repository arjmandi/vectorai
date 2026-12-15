"""Locate a human synopsis among the other chapter views of the same volume."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .article_cosine import Independent, save

HOME = Path(__file__).resolve().parents[1] / "tmp" / "shelf"


@torch.inference_mode()
def normalized(net, texts, batch=32):
    owner = []
    chunks = []
    for i, x in enumerate(texts):
        v = net.t.encode(x, add_special_tokens=False).ids
        for j in range(0, len(v), 254):
            owner.append(i)
            chunks.append([101, *v[j : j + 254], 102])
    n = np.array([len(row) for row in chunks])
    order = np.argsort(n, kind="stable")
    means = np.zeros((len(texts), 384), "d")
    for start in range(0, len(order), batch):
        take = order[start : start + batch]
        raw = np.zeros((len(take), n[take[-1]]), np.int64)
        for k, r in enumerate(take):
            raw[k, : n[r]] = chunks[r]
        x = torch.from_numpy(raw)
        mask = x != 0
        out = net.net(input_ids=x, attention_mask=mask.long()).last_hidden_state
        z = (out * mask[:, :, None]).sum(1)
        v = torch.nn.functional.normalize(z, dim=1).numpy()
        np.add.at(means, np.asarray(owner)[take], v * (n[take, None] - 2))
    return means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-14)


def ranks(scores, j):
    actual = scores[j]
    ahead = int((scores > actual).sum())
    tied = int((scores == actual).sum())
    rr = np.mean(1.0 / np.arange(1 + ahead, 1 + ahead + tied))
    top = 0.0 if ahead else 1.0 / tied
    margin = actual - np.max(np.delete(scores, j))
    return np.array([actual, top, rr, margin])


def volume(net, split, bid):
    x = HOME / f"{split}-{bid}-views.json"
    r = HOME / f"{split}-{bid}.reference"
    views = json.loads(x.read_bytes())
    ref = json.loads(r.read_bytes())
    local = [ref["book"], *ref["chapters"]]
    cells = {}

    def loc(s):
        return cells.setdefault(s, len(cells))

    targets = [list(map(loc, y)) for y in local]
    selected = {}
    for tag, obj in views.items():
        for j in range(3):
            selected[tag, j] = np.array([loc(q[j if tag != "source" else 0]) for q in obj])
    fp = HOME / f"{split}-{bid}-match.npz"
    key = hashlib.sha256(json.dumps(list(cells)).encode()).hexdigest()
    if fp.exists():
        with np.load(fp) as f:
            if key != f["key"].item():
                raise ValueError("Cache does not belong to these views")
            mat = f["mat"]
    else:
        mat = normalized(net, list(cells))
        tmp = fp.with_suffix(".temporary.npz")
        np.savez(tmp, key=key, mat=mat)
        tmp.replace(fp)
    stats = []
    n = len(local) - 1
    for (tag, j), index in selected.items():
        cand = mat[index]
        sim = (mat[targets[0]] @ cand[0]).mean()
        stats.append(
            dict(
                book=bid,
                method=tag,
                slot=j,
                axis="book",
                branch=0,
                n=1,
                cosine=sim,
                top=None,
                reciprocal=None,
                margin=None,
                chance=None,
                references=len(targets[0]),
            )
        )
        if n < 2:
            continue
        for a, v in enumerate(targets[1:]):
            scores = mat[v] @ cand[1:].T
            result = np.mean([ranks(s, a) for s in scores], 0)
            stats.append(
                dict(
                    book=bid,
                    method=tag,
                    slot=j,
                    axis="chapter",
                    branch=a + 1,
                    n=n,
                    cosine=result[0],
                    top=result[1],
                    reciprocal=result[2],
                    margin=result[3],
                    chance=1 / n,
                    references=len(v),
                )
            )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "test"])
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model = Independent()
    start = time.perf_counter()
    rows = []
    for g, bid in enumerate(json.loads((HOME / f"ids_{a.split}.json").read_bytes())):
        obs = volume(model, a.split, bid)
        rows += obs
        print(g, bid, len(obs), round(time.perf_counter() - start, 1), flush=True)
    save("story_" + a.split + "_matching", rows)
