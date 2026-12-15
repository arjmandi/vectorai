"""PyTorch versus optimized interaction code on the same standalone encoder outputs."""

import argparse
import tempfile

import mlx.core as mx
import numpy as np
import torch

from src import aperture, stitch
from src.address_kernel import kernel
from src.data import CACHE, squad
from src.net import Net

from .common import write
from .stitch_predictions import path, prepared, regions


def inputs(bank, rows, hidden):
    length = bank.length[rows]
    ix = np.arange(length.max())
    keep = ix[None, :] < length[:, None]
    offsets = bank.ptr[rows, None] + np.where(keep, ix, 0)
    return torch.from_numpy(hidden[offsets].astype("f")), torch.from_numpy(keep)


@torch.inference_mode()
def verify(device="cpu", count=8, cut=9, smoke=False):
    torch.set_num_threads(1)
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    panel = squad("tune")
    with np.load(CACHE / "tune-rank.npz") as f:
        ids = f["prior"][:, :8]
    rng = np.random.default_rng(411)
    queries = rng.choice(len(ids), count, replace=False)
    subset, loc = np.unique(ids[queries], return_inverse=True)
    loc = loc.reshape(count, 8)
    docs = [panel.docs[i] for i in subset]
    questions = [panel.queries[j] for j in queries]
    refnet, digest = prepared(cut)
    bge, head = Net("bge"), aperture.Head()
    upper = stitch.Upper(path(cut))
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:

        class Tap:
            def __init__(self):
                self.captured = []

            def document(self, x):
                self.captured.append(np.array(x))
                return upper.document(x)

        tap = Tap()
        stitch.write(folder, bge, head, tap, docs)
        from pathlib import Path

        d = aperture.restore(Path(folder) / "tokens.npz")
        memory = stitch.load(folder, d)
        hidden = np.empty((len(d.token), 384), "f2")
        cursor = 0
        order = np.argsort(d.length, kind="stable")
        for raw in tap.captured:
            for i, j in enumerate(order[cursor : cursor + len(raw)]):
                hidden[d.ptr[j] : d.ptr[j + 1]] = raw[i, 1 : d.length[j] + 1]
            cursor += len(raw)
        assert cursor == len(d.length)
        q = aperture.encode(bge, head, questions, "query")
    i, j = np.indices(loc.shape)
    rows, which, where = i.ravel(), j.ravel(), loc.ravel()
    result, size = stitch.infer(upper, memory, q, d, rows, where, which, batch=23)
    expected = []
    code = np.array(q.code)
    for start in range(0, len(rows), 20):
        s = slice(start, start + 20)
        query, okq = inputs(q, rows[s], code)
        doc, okd = inputs(d, where[s], hidden)
        okd &= torch.arange(okd.shape[1])[None, :] < (381 - okq.sum(1))[:, None]
        cls = torch.from_numpy(q.ref[rows[s]].astype("f"))
        z = refnet(query, okq, doc, okd, cls, bits=8).numpy()
        expected.append(kernel().decode(z, regions(okd.numpy(), which[s]), 30))
    gold = np.concatenate(expected)
    assert np.array_equal(result[:, 0], gold[:, 0])
    errors = abs(result[:, 3:5] - gold[:, 3:5])
    changed = (result[:, 1:3] != gold[:, 1:3]).any(1)
    row = dict(
        device=device,
        n=count,
        pairs=len(result),
        cut=cut,
        digest=digest,
        padded=size,
        mean_error=errors.mean(),
        p95=np.quantile(errors, 0.95),
        max_error=errors.max(),
        changes=changed.sum(),
        first=changed[which == 0].sum(),
    )
    print(row, flush=True)
    if not smoke:
        write("stitch_parity_" + device, [row])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    verify(args.device, args.n, smoke=args.smoke)
