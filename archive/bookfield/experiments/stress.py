"""Dense streamed evaluation. Both generators visit every node on each booked curve."""

import resource
import sys
import time

import numpy as np
import torch

from src.field import analytic, basis, exact_root, generate, load, solve_grid
from src.memory import get_level

from .common import BOOKS, TMP, metrics, supports, write


def run(b, r, model, cap=4_194_304):
    mem = get_level(b)
    query = np.load(TMP / f"{b}-questions.npz")["hidden"]
    _, bias = mem.params(query)
    shape = bias.shape[:-1]
    p = bias.reshape(-1, 4)
    start = time.perf_counter()
    coeff = generate(model, bias).reshape(-1, 9)
    op = time.perf_counter() - start
    ref = exact_root(p)
    x = np.linspace(-1, 1, r, dtype="f")
    B = basis(r)
    block = max(1, min(cap // r, len(p)))
    peak = 0
    ne = ae = nc = ac = maxv = 0.0
    z1 = []
    z2 = []
    e = 0.0
    for i in range(0, len(p), block):
        part = p[i : i + block]
        t = time.perf_counter()
        neural = coeff[i : i + block] @ B
        ne += time.perf_counter() - t
        t = time.perf_counter()
        direct = analytic(part[:, None, :], x)
        ae += time.perf_counter() - t
        err = np.abs(neural - direct)
        maxv = max(maxv, float(err.max()))
        e += float(err.sum(dtype="d"))
        nc += float(neural.sum(dtype="d"))
        ac += float(direct.sum(dtype="d"))
        z1.append(solve_grid(neural))
        z2.append(solve_grid(direct))
        peak = max(peak, neural.nbytes)
        del direct, neural, err
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    rows = []

    def rank(y):
        return np.argsort(-y.reshape(shape), axis=1, kind="stable")

    refbest = np.sort(rank(ref)[:, :3], axis=1)
    for name, val, t, check in [("ddim", z1, ne, nc), ("analytic", z2, ae, ac)]:
        out = np.concatenate(val)
        order = rank(out)
        agree = np.all(np.sort(order[:, :3], axis=1) == refbest, axis=1)
        rows.append(
            dict(
                book=b,
                method=name,
                nodes=r,
                curves=len(p),
                entries=len(p) * r,
                peak_tile=peak,
                maxrss_bytes=rss,
                generation_s=op if name == "ddim" else 0.0,
                sampling_s=t,
                checksum=check,
                max_field_diff=maxv,
                mean_field_diff=e / (r * len(p)),
                mae=abs(out - ref).mean(),
                max_error=abs(out - ref).max(),
                same_top3=int(agree.sum()),
                **metrics(order, supports(b)),
            )
        )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    model = load()
    rows = []
    for r in [33, 257, 4097, 65537]:
        for b in BOOKS:
            res = run(b, r, model)
            rows.extend(res)
            print(
                b,
                r,
                res[0]["entries"],
                res[0]["mae"],
                res[0]["hit3"],
                res[0]["sampling_s"],
                res[1]["sampling_s"],
                flush=True,
            )
            write("stress", rows)
