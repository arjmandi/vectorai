"""Reader-independent Q/K/V graph construction from the ninth BGE layer on CPU."""

import argparse
import csv
import json
import time
from functools import lru_cache

import numpy as np
import torch

from .literary_bert import CACHE, RESULTS, Encoder

P = CACHE / "accounts" / "phrases"


def blocks(model, rows, limit):
    tokenizer = model.tokenizer
    tokenizer.no_truncation()
    tokenizer.no_padding()

    @lru_cache(maxsize=200000)
    def code(s):
        ids = tokenizer.encode(s, add_special_tokens=False).ids
        return ids if ids and 0 not in ids and len(ids) <= limit - 2 else [100]

    out = []
    base = 0
    for doc in rows:
        words = doc["terms"]
        values = [code(s) for s in words]
        ends = set(doc["ends"])
        i = 0
        while i < len(words):
            j = i
            room = limit - 2
            anchor = i
            while j < len(words) and len(values[j]) <= room:
                room -= len(values[j])
                j += 1
                if j in ends and room < limit * 0.4:
                    anchor = j
            if anchor > i and j < len(words):
                j = anchor
            assert j > i
            local = values[i:j]
            seq = [101, *[p for elem in local for p in elem], 102]
            out.append((seq, [len(s) for s in local], i + base))
            i = j
        base += len(words)
    return out, base


@torch.inference_mode()
def prepare(net, items, layer=9, k=8):
    length = max(len(f[0]) for f in items)
    n = max(len(f[1]) for f in items)
    b = len(items)
    words = torch.zeros((b, n, length), dtype=torch.float32)
    raw = np.zeros((b, length), np.int64)
    positions = []
    mask = []
    for i, (seq, sizes, start) in enumerate(items):
        raw[i, : len(seq)] = seq
        z = np.repeat(np.arange(len(sizes)), sizes)
        words[i, z, np.arange(1, len(seq) - 1)] = 1.0
        mask.extend((i, t) for t in range(len(sizes)))
        positions.extend(range(start, start + len(sizes)))
    x = torch.from_numpy(raw)
    m = x != 0
    out = net.model(input_ids=x, attention_mask=m.long(), output_hidden_states=True)
    src = out.hidden_states[layer - 1]
    sub = net.model.encoder.layer[layer - 1].attention.self

    def project(weight):
        return weight(src).reshape(b, length, 12, 32).transpose(1, 2)

    q, key, v = map(project, (sub.query, sub.key, sub.value))
    attention = (
        ((q @ key.transpose(-1, -2)) * (32**-0.5))
        .masked_fill(~m[:, None, None, :], float("-inf"))
        .softmax(-1)
    )
    group = words / words.sum(-1, keepdim=True).clamp(min=1)
    # Mean incoming weight of a word's subtoken queries, total weight of its keys.
    graph = (group @ attention.mean(1)) @ words.transpose(-1, -2)
    edges, ix = torch.topk(graph, min(n, k), dim=-1)
    code = group @ out.hidden_states[layer]
    a = attention[:, :, 0] @ words.transpose(-1, -2)
    entropy = -(attention.clamp(min=1.0e-25).log() * attention).sum(-1)
    summary = torch.cat(
        [
            a.transpose(1, 2),
            group @ attention[:, :, :, 0].transpose(1, 2),
            group @ (v.norm(dim=-1).transpose(1, 2)),
            group @ entropy.transpose(1, 2),
            group @ (attention @ v).norm(dim=-1).transpose(1, 2),
            graph.sum(1).unsqueeze(-1),
            graph.sum(-1).unsqueeze(-1),
            graph.diagonal(dim1=-2, dim2=-1).unsqueeze(-1),
            edges[:, :, :1],
        ],
        -1,
    )
    selection = tuple(np.array(mask).T)
    index = ix[selection].numpy()
    weights = edges[selection].numpy()
    shift = np.array([v[2] for v in items])[selection[0], None]
    index = np.where(weights > 0.0, index, 0)
    if n < k:
        index = np.pad(index, ((0, 0), (0, k - n)))
        weights = np.pad(weights, ((0, 0), (0, k - n)))
    return (
        np.array(positions),
        code[selection].numpy(),
        summary[selection].numpy(),
        index + shift,
        weights,
    )


def run(net, split, limit, batch, k=8, block=64):
    docs = json.loads((P / f"{split}.json").read_bytes())
    summary = []
    origin = time.perf_counter()
    for start in range(0, len(docs), block):
        target = P / f"{split}-{start}.npz"
        rows = docs[start : start + block]
        if target.exists():
            with np.load(target) as f:
                assert f["limit"] == limit and len(rows) == len(f["ptr"]) - 1 and f["k"] == k
                info = json.loads(f["info"].item())
        else:
            t0 = time.perf_counter()
            work, n = blocks(net, rows, limit)
            order = np.argsort([len(x[0]) for x in work], kind="stable")
            ptr = np.r_[0, np.cumsum([len(x["terms"]) for x in rows])]
            assert ptr[-1] == n
            states = np.zeros((n, 384), "f2")
            head = np.zeros((n, 64), "f2")
            adj = np.full((n, k), -1, "i")
            weights = np.zeros((n, k), "f2")
            for t in range(0, len(work), batch):
                sel, p, h, idx, val = prepare(net, [work[i] for i in order[t : t + batch]], k=k)
                states[sel] = p
                head[sel] = h
                adj[sel] = idx
                weights[sel] = val
            assert (
                np.isfinite(states).all() and np.isfinite(head).all() and np.isfinite(weights).all()
            )
            assert np.all(adj >= 0)
            for a, b in zip(ptr[:-1], ptr[1:], strict=True):
                assert a <= adj[a:b].min() <= adj[a:b].max() < b
                adj[a:b] -= a
            info = dict(
                split=split,
                first=start,
                documents=len(rows),
                words=n,
                chunks=len(work),
                tokens=sum(len(v[0]) for v in work),
                elapsed=time.perf_counter() - t0,
                retained=float(weights.astype("f").sum(1).mean()),
                keymass=float(head[:, -3].astype("f").mean()),
            )
            temp = target.with_suffix(".temporary.npz")
            np.savez(
                temp,
                state=states,
                head=head,
                adj=adj.astype("u2"),
                mass=weights,
                limit=limit,
                k=k,
                ptr=ptr,
                info=json.dumps(info),
            )
            temp.replace(target)
        summary.append(info)
        print(
            split,
            start,
            len(docs),
            info["words"],
            round(time.perf_counter() - origin, 2),
            flush=True,
        )
    with (RESULTS / f"phrase_encode_{split}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--limit", type=int, default=224)
    p.add_argument("jobs", nargs="+", choices=["train", "dev", "test"])
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    net = Encoder()
    for part in a.jobs:
        run(net, part, a.limit, a.batch)
