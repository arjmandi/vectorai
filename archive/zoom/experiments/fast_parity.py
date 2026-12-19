"""Compare the compiled field directly with the frozen independent PyTorch run."""

import argparse
import time

import mlx.core as mx
import numpy as np

from src.aperture import encode, predict, restore, save
from src.data import CACHE, squad
from src.fast_field import FastField
from src.net import Net
from src.pointer import anchors

from .aperture_eval import HOME
from .common import write


def verify(split, n, tags, device):
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    panel = squad(split)
    rows = np.random.default_rng(9541).choice(len(panel.queries), size=n, replace=False)
    results = []
    for tag in tags:
        with np.load(HOME / f"{split}_posterior_{tag}.npz") as f:
            ids = f["ids"][rows]
            ptr = f["ptr"]
            logits = f["logit"]
            known = f["evidence"][rows]
        docs, local = np.unique(ids, return_inverse=True)
        local = local.reshape(n, 8)
        serial = (8 * rows[:, None] + np.arange(8)).ravel()
        expected = [logits[ptr[k] : ptr[k + 1]].astype("f") for k in serial]
        actual = np.concatenate([anchors(x[None]) for x in expected]).reshape(n, 8, 6)
        with np.load(CACHE / f"{split}-rank.npz") as f:
            assert np.array_equal(f["prior"][rows, :8], ids)
            prior = f["b"][rows, :8]
        gold = (prior + 2 * known).argmax(1)
        for dtype in ("float32", "float16"):
            t = time.perf_counter()
            prec = getattr(mx, dtype)
            net = Net("bge", dtype=prec)
            head = FastField(tag, dtype=prec)
            q = encode(net, head, [panel.queries[j] for j in rows], "query", batch=24)
            d = encode(net, head, [panel.docs[j] for j in docs], "doc", batch=24)
            for block, side, ix in ((q, "query", rows), (d, "doc", docs)):
                with np.load(HOME / f"{split}_{side}.npz") as f:
                    p = f["ptr"]
                    token = f["ids"]
                    boundaries = f["slots"]
                for i, j in enumerate(ix):
                    assert np.array_equal(block.ids(i), token[p[j] : p[j + 1]])
                    assert np.array_equal(
                        block.spans[block.ptr[i] : block.ptr[i + 1]], boundaries[p[j] : p[j + 1]]
                    )
            for bits in (16, 8):
                path = CACHE / f"test-field-{device}-{tag}-{bits}.npz"
                save(d, path, bits)
                bank = restore(path)
                bank.code = bank.code.astype(prec)
                raw, forecast = predict(head, q, bank, local, batch=64, full=True)
                err = abs(np.concatenate(forecast) - np.concatenate(expected))
                stats = dict(
                    tag=tag,
                    device=device,
                    split=split,
                    n=n,
                    dtype=dtype,
                    bits=bits,
                    positions=len(err),
                    mean=err.mean(),
                    p99=np.quantile(err, 0.99),
                    largest=err.max(),
                    span_changes=int((raw[:, :, :2] != actual[:, :, :2]).any(2).sum()),
                    evidence_error=abs(raw[:, :, 2] - known).max(),
                    changes=int(((prior + 2 * raw[:, :, 2]).argmax(1) != gold).sum()),
                    seconds=time.perf_counter() - t,
                )
                results.append(stats)
                print(stats, flush=True)
                write(f"fast_parity_{device}", results)
                path.unlink()
            del net, head
            mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="gpu", choices=["cpu", "gpu"])
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--split", default="tune")
    p.add_argument("--tags", nargs="+", default=["dflow", "donce", "dlocal"])
    verify(**vars(p.parse_args()))
