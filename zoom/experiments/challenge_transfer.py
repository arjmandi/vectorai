"""Project source states as they stream. Retain neither giant hidden states nor labels."""

import argparse
import json
import time

import numpy as np
import torch
from safetensors.torch import load_file

from src.pointer import anchors

from .aperture_embed import encode
from .aperture_head import HOME, OUT, Bank, Locator
from .literary_bert import Encoder


def view(raw):
    obj = Bank.__new__(Bank)
    obj.data = torch.from_numpy(raw["x"])
    obj.ref = torch.from_numpy(raw["cls"])
    obj.ptr = raw["ptr"]
    obj.length = np.diff(obj.ptr)
    obj.ids = torch.from_numpy(raw["ids"])
    obj.slots = raw["slots"]
    return obj


@torch.inference_mode()
def run(encoder, net, split, tag, block):
    a = json.loads((HOME / f"transfer-{split}.json").read_bytes())
    ids = np.asarray(a["ids"], int)
    index = ids.ravel()
    rows = np.repeat(np.arange(len(ids)), 8)
    t0 = time.perf_counter()
    q = view(encode(encoder, a["query"], "query"))
    docs = np.unique(index)
    data = np.zeros((len(index), 6), "d")
    coords = np.zeros((len(index), 2), "i")
    durations = []
    for offset in range(0, len(docs), block):
        part = docs[offset : offset + block]
        ix = np.flatnonzero((index >= part[0]) & (index <= part[-1]))
        left = np.searchsorted(part, index[ix])
        assert np.array_equal(part[left], index[ix])
        t1 = time.perf_counter()
        path = HOME / f"transfer-{split}-{tag}-{offset}-{block}.npz"
        if path.exists():
            with np.load(path) as f:
                assert np.array_equal(ix, f["ix"]) and np.array_equal(index[ix], f["docs"])
                data[ix] = f["scores"]
                coords[ix] = f["chars"]
                durations.append(f["times"].tolist())
            continue
        d = view(encode(encoder, [a["doc"][j] for j in part], "doc", batch=24))
        t2 = time.perf_counter()
        order = np.argsort(d.length[left], kind="stable")
        for low in range(0, len(order), 96):
            s = order[low : low + 96]
            use = ix[s]
            loc = left[s]
            raw = net(*q.batch(rows[use]), *d.batch(loc)[:3])
            values = anchors(raw.numpy())
            data[use] = values
            lo, hi = values[:, :2].astype(int).T
            assert np.all((0 <= lo) & (lo < hi) & (hi <= d.length[loc]))
            coords[use, 0] = d.slots[d.ptr[loc] + lo, 0]
            coords[use, 1] = d.slots[d.ptr[loc] + hi - 1, 1]
        del d
        t3 = time.perf_counter()
        durations.append([t2 - t1, t3 - t2])
        tmp = path.with_suffix(".temporary.npz")
        np.savez(tmp, ix=ix, docs=index[ix], scores=data[ix], chars=coords[ix], times=durations[-1])
        tmp.replace(path)
        print(split, offset + len(part), len(docs), len(ix), round(t3 - t0, 2), flush=True)
    assert np.all(coords[:, 1] > coords[:, 0])
    np.savez(
        HOME / f"transfer-{split}-{tag}.npz",
        ids=ids,
        pointers=data.reshape(*ids.shape, 6),
        slots=coords.reshape(*ids.shape, 2),
        times=durations,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tag", default="main")
    p.add_argument("--block", type=int, default=384)
    p.add_argument("splits", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model = Locator()
    model.load_state_dict(load_file(str(OUT / f"aperture-{a.tag}.safetensors")))
    model.eval()
    encoder = Encoder()
    for split in a.splits:
        run(encoder, model, split, a.tag, a.block)
