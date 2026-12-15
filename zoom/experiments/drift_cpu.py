"""Write fresh CPU context vectors for source- and query-side crossover checks."""

import hashlib
from time import perf_counter

import numpy as np
import torch

from src.data import CACHE
from src.shelf import Store

from .common import write
from .hop_encode import array
from .price_live import write_book
from .volume_data import full
from .words_front import STORE, Builder

INDEX = (24, 28, 32, 36, 40)
HOME = CACHE / "drift"


def sign(questions):
    return hashlib.sha256(repr(questions).encode()).hexdigest()


class Vectors:
    """Save sentence vectors by invocation, with a hash of the exact ordered input text."""

    def __init__(self, base=None, saved=None):
        self.base = base
        self.saved = saved if saved is not None else {}
        self.n = 0

    def request(self, texts):
        k = str(self.n)
        self.n += 1
        digest = sign(texts)
        if self.base is None:
            if str(self.saved["hash" + k]) != digest:
                raise ValueError("Wrong query encodings")
        else:
            self.saved["hash" + k] = digest
        return k

    def embed(self, texts, limit, batch):
        k = self.request(texts)
        if self.base is not None:
            v, c = self.base.embed(texts, limit, batch)
            self.saved["out" + k] = v
            self.saved["count" + k] = c
        return self.saved["out" + k], self.saved["count" + k]

    def encode_query(self, texts, **kwargs):
        k = self.request(texts)
        if self.base is not None:
            response = self.base.encode_query(texts, **kwargs)
            self.saved["out" + k] = np.stack([array(a) for a in response])
        return self.saved["out" + k]


def store(j, parts):
    s = parts["late"]
    ptr, bank = parts["fragments"]
    np.savez(
        HOME / f"bank-{j}.npz",
        dense=parts["dense"],
        tokens=s.tokens,
        scale=s.scale,
        ptr=s.ptr,
        short=ptr,
        bank=bank,
    )


def recall(j):
    with np.load(HOME / f"bank-{j}.npz") as f:
        return dict(
            dense=f["dense"],
            late=Store(f["tokens"], f["scale"], f["ptr"]),
            fragments=(f["short"], f["bank"]),
        )


def opened(j, start):
    with np.load(HOME / f"vectors-{j}-{start}.npz") as data:
        return tuple(
            Vectors(saved={k[1:]: data[k] for k in data if k[0] == prefix}) for prefix in ("d", "m")
        )


def block(j, start):
    with np.load(STORE / f"ask-{j}-{start}.npz") as f:
        return (f["questions"].tolist(), f["ids"], f["x"])


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    HOME.mkdir(exist_ok=True)
    b = Builder()
    records = []
    for j in INDEX:
        t = perf_counter()
        x = full(j)
        parts, ledger = write_book(b, j, x["docs"], x["offsets"])
        parts["fragments"], r = b.write_short(x["docs"], j)
        ledger.append(r)
        store(j, parts)
        for start in range(0, len(x["questions"]), 32):
            q, old, prior = block(j, start)
            if q != x["questions"][start : start + 32]:
                raise ValueError("Changed original request order")
            dense, multi = b.dense, b.multi
            b.dense = Vectors(dense)
            b.multi = Vectors(multi)
            ids, data, _ = b.serve(parts, q)
            np.savez(
                HOME / f"vectors-{j}-{start}.npz",
                **{"d" + k: v for k, v in b.dense.saved.items()},
                **{"m" + k: v for k, v in b.multi.saved.items()},
            )
            b.dense, b.multi = dense, multi
            records.append(
                dict(
                    book=j,
                    start=start,
                    n=len(q),
                    ordered=((ids != old).any(1)).sum(),
                    sets=(np.sort(ids, axis=1) != np.sort(old, axis=1)).any(1).sum(),
                    features=(prior != data).any((1, 2)).sum(),
                    max_delta=np.max(np.abs(prior.astype(float) - data)),
                    mean_delta=np.mean(np.abs(prior.astype(float) - data)),
                )
            )
        print(j, len(x["questions"]), round(perf_counter() - t, 3), records[-1], flush=True)
        del parts
    write("context_drift_cpu", records)


if __name__ == "__main__":
    run()
