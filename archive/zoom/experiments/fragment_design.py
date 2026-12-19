"""Question and passage granularity experiment. No evaluation file is opened here."""

import argparse
import json
import time

import numpy as np

from src.connections import Dictionary
from src.fragment_response import order_effect, planes, scale
from src.fragments import decode

from .common import write
from .hop_data import titles
from .path_design import read
from .volume_data import BASE, full

ROOT = BASE / "fragments"
FUSION = (0.25, 0.5, 1, None)


def cache(j):
    return ROOT / f"response-{j}.npz"


def broaden(mixed, broad, width, additions=FUSION):
    z = scale(broad)
    base = scale(mixed)
    variants = [z if v is None else base + v * z for v in additions]
    return np.argsort(-np.array(variants), axis=1, kind="stable")[:, :width].astype("i")


def build(j, reader=read):
    start = time.perf_counter()
    x = full(j)
    ids, _, channels = reader(j)
    n, p = ids.shape
    with np.load(BASE / f"bge-{j}.npz") as f:
        d, q = (f[k].astype("f") for k in ("d", "q"))
    with np.load(BASE / f"scores-{j}.npz") as f:
        mixed = f["mixed"]
    assert np.array_equal(np.argsort(-mixed, axis=1, kind="stable")[:, :p], ids)
    with np.load(BASE / f"topic-mixed-{j}.npz") as f:
        keys, priors = f["keys"], f["weights"]
        topic = f["features"][np.arange(n)[:, None], ids]
    with np.load(ROOT / f"stage-{j}.npz") as f:
        ptr, ref, query, code, s = (f[k] for k in ("ptr", "ref", "q", "code", "scale"))
    assert len(d) == len(ptr) - 1 == mixed.shape[1] == len(x["docs"])
    assert len(q) == len(ref) - 1 == n == len(x["questions"])
    ready = time.perf_counter()
    bank = decode(code, s)
    packed = time.perf_counter()
    index = Dictionary.build(x["docs"])
    prep = time.perf_counter()
    rows = []
    ranks = []
    mask = []
    orders = []
    elapsed = np.zeros(5)
    for i, a in enumerate(ids):
        t = time.perf_counter()
        run = np.vstack((q[i], query[ref[i] : ref[i + 1]]))
        long = run @ d.T
        short = run @ bank.T
        t1 = time.perf_counter()
        feat, broad = planes(long[0], long[1:], short, ptr, a)
        t2 = time.perf_counter()
        rows.append(feat)
        ranks.append(broaden(mixed[i], broad, p))
        t3 = time.perf_counter()
        mask.append(index.count[a][:, keys[i]].toarray() > 0)
        t4 = time.perf_counter()
        orders.append(order_effect(channels[i], mixed[i, a]))
        elapsed += np.diff([t, t1, t2, t3, t4, time.perf_counter()])
    extra = {k: np.asarray([row[k] for row in rows], dtype="f2") for k in rows[0]}
    extra["order"] = np.asarray(orders, "f2")
    extra["topic"] = topic
    for k, v in extra.items():
        if v.shape[:2] != (n, p) or not np.isfinite(v).all():
            raise ValueError(f"{k} in volume {j}")
    clock = time.perf_counter()
    data = dict(
        ids=ids.astype("i"),
        expanded=np.asarray(ranks),
        weights=priors,
        links=np.packbits(mask, axis=2),
        df=index.df[keys].astype("i"),
        **extra,
    )
    info = dict(
        book=j,
        n=n,
        docs=len(d),
        width=p,
        load=ready - start,
        unpack=packed - ready,
        words=prep - packed,
        compute=clock - prep,
        products=elapsed[0],
        reduction=elapsed[1],
        fusion=elapsed[2],
        membership=elapsed[3],
        order=elapsed[4],
        bytes=sum(v.nbytes for v in data.values()),
    )
    tmp = cache(j).with_suffix(".part.npz")
    np.savez(tmp, **data, meta=json.dumps(info))
    tmp.replace(cache(j))
    return info


def run(part, wait):
    log = []
    for j in titles(part):
        if wait:
            deadline = time.monotonic() + 3600
            while not (ROOT / f"stage-{j}.npz").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Waiting for {j}")
                time.sleep(8)
        if cache(j).exists():
            with np.load(cache(j)) as f:
                info = json.loads(str(f["meta"]))
        else:
            info = build(j)
        print(j, info["n"], round(info["load"], 2), round(info["compute"], 2), flush=True)
        log.append(info)
    write(f"fragment_design_{part}", log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="+", choices=("train", "val", "test"))
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    for part in args.parts:
        run(part, args.wait)
