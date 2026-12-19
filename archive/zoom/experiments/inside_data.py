"""Output-only supervision of intermediate verifier states. No query labels enter this script."""

import sys
import time

import numpy as np
import torch

from src.data import CACHE
from src.focus_path import Focus, pack
from src.paid_spans import WIDTHS
from src.queue_reader import width_input
from src.selective import proposed

from .clip_qa import HOME, Set
from .common import write
from .focus_check import Ordered
from .focus_cpu import Reference

FOLDER = CACHE / "inside"
LAYERS = (4, 6, 8)


class Capture(Reference):
    def __init__(self):
        super().__init__()
        self.states = {}

    def finish(self, x, u, p):
        y = super().finish(x, u, p)
        step = 1 + int(p.split(".")[2])
        if step in LAYERS:
            self.states[step] = y
        return y


def training(pilot=False):
    data = Set("tune", "main")
    with np.load(HOME / "tune_main_anchors.npz") as f:
        assert np.array_equal(data.ids, f["ids"])
        order = proposed(data.prior, f["raw"], 2.0)[0]
    rng = np.random.default_rng(7633)
    steps = rng.permutation(len(order))
    if pilot:
        steps = steps[:384]
    tasks = []
    for j in steps:
        for i in order[j, : 1 + int(rng.random() < 0.25)]:
            mode = rng.choice(WIDTHS, p=[0.4, 0.28, 0.22, 0.10])
            q = data.query[data.qp[j] : data.qp[j + 1]]
            doc = data.ids[j, i]
            d = data.doc[data.dp[doc] : data.dp[doc + 1]]
            index = 8 * j + i
            z = data.x[data.pos[index] : data.pos[index + 1]].astype("f")
            v = width_input(q, d, int(i), str(mode), z)
            tasks.append((int(j), int(i), v, z))
    return tasks


def validation():
    source = Ordered(128)
    tasks = []
    for i, j, _, seq, logs in source.batches:
        for a, b, v, z in zip(i, j, seq, logs, strict=True):
            tasks.append((int(source.rows[a]), int(b), v, z))
    return tasks


def split_folder(key):
    return FOLDER / key


class Data:
    def __init__(self, key):
        root = split_folder(key)
        with np.load(root / "pairs.npz") as f:
            self.ptr = f["ptr"]
            self.prior = f["prior"]
            self.label = f["logits"]
            self.address = f["ids"]
            self.orig = f["origin"]
        self.size = np.diff(self.ptr)
        self.root = root
        self.n = len(self.size)
        if not (
            len(self.prior) == len(self.label) == self.ptr[-1]
            and self.size.min() > 1
            and np.isfinite(self.label).all()
            and np.isfinite(self.prior).all()
        ):
            raise ValueError("Check teacher states")

    def layer(self, k):
        a = np.load(self.root / f"step{k}.npy", mmap_mode="r")
        if a.shape != (int(self.ptr[-1]), 384):
            raise ValueError("Unaligned hidden states")
        return a


def build(key):
    start = time.perf_counter()
    tasks = training(key == "pilot") if key != "check" else validation()
    pairs = np.array([[a, b] for a, b, _, _ in tasks])
    regions = np.array([v[2][0] for _, _, v, _ in tasks])
    n = len(pairs)
    lengths = np.array([len(v[0]) for _, _, v, _ in tasks])
    ptr = np.r_[0, np.cumsum(regions[:, 1] - regions[:, 0] + 1)]
    count = int(ptr[-1])
    path = split_folder(key)
    path.mkdir(parents=True, exist_ok=True)
    label = np.empty((count, 2), "f")
    prior = np.empty_like(label)
    maps = {
        k: np.lib.format.open_memmap(
            path / f"step{k}.npy", mode="w+", dtype="f2", shape=(count, 384)
        )
        for k in LAYERS
    }
    print(key, n, count, lengths.sum(), flush=True)
    net = Capture()
    order = np.argsort(lengths, kind="stable")
    for start_id in range(0, n, 32):
        ix = order[start_id : start_id + 32]
        layout = pack([tasks[j][2] for j in ix], [tasks[j][3] for j in ix], Focus())
        out = net(layout, False)
        place = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in ix])
        keep = np.arange(layout.ids.shape[1])
        used = (keep < 1) | ((keep >= regions[ix, 0, None]) & (keep < regions[ix, 1, None]))
        assert np.array_equal(used.sum(1), np.diff(ptr)[ix])
        label[place] = out[used]
        for k in LAYERS:
            maps[k][place] = net.states[k].numpy()[used]
        for j in ix:
            m = ptr[j]
            a, b, _, s = regions[j]
            prior[m] = 0.0
            prior[m + 1 : ptr[j + 1]] = tasks[j][3][s : s + b - a, :2]
        if start_id % 1024 == 0 or start_id + 32 >= n:
            print(key, start_id + len(ix), n, round(time.perf_counter() - start, 1), flush=True)
    for x in maps.values():
        x.flush()
    np.savez(
        path / "pairs.npz", ptr=ptr, prior=prior, logits=label, ids=pairs, origin=regions[:, 3]
    )
    data = Data(key)
    assert np.array_equal(data.ptr, ptr)
    rows = []
    for k in LAYERS:
        d = data.layer(k)
        assert all(np.isfinite(d[i : i + 65536]).all() for i in range(0, len(d), 65536))
        rows.append(
            dict(
                part=key,
                layer=k,
                questions=len(np.unique(pairs[:, 0])),
                pairs=n,
                input_tokens=lengths.sum(),
                saved=count,
                seconds=time.perf_counter() - start,
                state_bytes=d.nbytes,
                both_scores=prior.nbytes + label.nbytes,
            )
        )
    write("inside_data_" + key, rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for z in sys.argv[1:]:
        assert z in ("pilot", "tune", "check")
        build(z)
