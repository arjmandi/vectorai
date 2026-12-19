"""Score common question-passage pairs. Generated data are private transient working files."""

import argparse
import time

import mlx.core as mx
import numpy as np

from src.slim import Slim
from src.slim_span import pack, summarize

from .aperture_eval import Data
from .common import write
from .pointer_eval import population
from .slim_setup import CANDIDATES, HOME


def run(net, tag, split, batch, replace):
    path = HOME / tag / (split + ".npz")
    if path.exists() and not replace:
        with np.load(path) as a:
            return {
                k: a[k].item() for k in ("tag", "split", "pairs", "seconds", "tokens", "truncated")
            }
    data = Data(split, "main")
    rows = population(split)
    q = np.repeat(rows, 8)
    ids = data.ids[rows]
    d = ids.ravel()
    nq = np.diff(data.qp)[q]
    nd = np.minimum(np.diff(data.dp)[d], 381 - nq)
    assert np.min(nd) > 0
    size = nd + nq + 3
    order = np.argsort(size, kind="stable")
    answers = np.empty((len(q), 10), "f")
    t0 = time.perf_counter()
    for cut in range(0, len(q), batch):
        sel = order[cut : cut + batch]
        qi = [data.text[data.qp[i] : data.qp[i + 1]] for i in q[sel]]
        doc = [data.doc[data.dp[i] : data.dp[i + 1]] for i in d[sel]]
        x, t, at, n = pack(qi, doc)
        assert np.array_equal(n, nd[sel])
        answers[sel] = summarize(net.predict(x, t), at, n)
        if cut % (batch * 128) == 0:
            print(
                tag, split, cut, len(q), x.shape[1], round(time.perf_counter() - t0, 2), flush=True
            )
    assert np.isfinite(answers).all()
    log = dict(
        tag=tag,
        split=split,
        pairs=len(q),
        seconds=time.perf_counter() - t0,
        tokens=int(size.sum()),
        truncated=int((nd < np.diff(data.dp)[d]).sum()),
    )
    work = path.with_suffix(".temporary.npz")
    np.savez(work, rows=rows, ids=ids, raw=answers.reshape(-1, 8, 10), **log)
    work.replace(path)
    print(log, flush=True)
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+")
    p.add_argument("--tags", nargs="+", default=list(CANDIDATES))
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--replace", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    report = []
    for tag in args.tags:
        net = Slim(tag)
        for part in args.splits:
            report.append(run(net, tag, part, args.batch, args.replace))
            write("slim_readers", report)
        del net
        mx.clear_cache()
