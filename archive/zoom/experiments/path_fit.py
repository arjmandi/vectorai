"""Train only on complete unambiguous training examples in a common proposal pool."""

import argparse
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT

from .common import write
from .hop_data import titles
from .path_design import WIDTH, read
from .volume_data import gold

MAX = 4
ORDER_SEED = 72894
SEED = 27616
EPOCHS = (3, 8, 16, 28)
KINDS = ("direct", "pool", "path", "disorder")
TREE = OUT / "paths_local.cbm"
HOPS = OUT / "paths_count.cbm"
SCALE = OUT / "paths_scale.npz"


def address(j, ids):
    if j not in titles("train"):
        raise ValueError("Labels reserved for training books")
    meta = gold(j)
    labels = []
    selected = []
    out = {
        "book": j,
        "total": len(ids),
        "unaligned": 0,
        "ambiguous": 0,
        "outside": 0,
        "used": 0,
        **{f"n{k}": 0 for k in range(1, MAX + 1)},
    }
    for i, (pieces, pool) in enumerate(zip(meta["target"], ids, strict=True)):
        options = [meta["aligned"][v] for v in pieces]
        if not all(options):
            out["unaligned"] += 1
            continue
        if not all(len(u) == 1 for u in options):
            out["ambiguous"] += 1
            continue
        support = np.flatnonzero(np.isin(pool, [u[0] for u in options]))
        if len(support) != len(pieces):
            out["outside"] += 1
            continue
        k = len(support)
        if not 1 <= k <= MAX:
            raise ValueError("Unsupported training count")
        selected.append(i)
        labels.append([*support, *([-1] * (MAX - k))])
        out["used"] += 1
        out[f"n{k}"] += 1
    return np.array(selected), np.array(labels, dtype=np.int64), out


def permutations(j, n, m):
    rng = np.random.default_rng(ORDER_SEED + j)
    return rng.random((n, m)).argsort(1)


def model(kind, epoch):
    if kind not in KINDS or epoch not in EPOCHS:
        raise ValueError("Unplanned fit")
    return OUT / f"paths_{kind}_{epoch}.npz"


def summary(a):
    # Input already sorted by mixed score. Include query-level features
    # and compare the sharpness of the head with the next 16 passages.
    return np.concatenate([a[:, 0], a[:, 1:5].mean(axis=1), a[:, 5:21].mean(axis=1)], 1)


def collect(channels=True, n_books=16):
    x, y, v, order, rows = [], [], [], [], []
    for j in titles("train")[:n_books]:
        ids, local, encoded = read(j)
        idx, targets, stats = address(j, ids)
        rows.append(stats)
        x.append(local[idx])
        y.append(targets)
        if channels:
            v.append(encoded[idx])
            order.append(permutations(j, len(ids), encoded.shape[2])[idx])
    data = (
        np.concatenate(x),
        np.concatenate(y),
        np.concatenate(v) if channels else None,
        np.concatenate(order) if channels else None,
        rows,
    )
    return data


def trees():
    x, y, _, _, rows = collect(False)
    write("path_training", rows)
    t0 = time.perf_counter()
    a = x.astype("f")
    # Limit temporary memory by computing moments in book-sized slices.
    means = np.zeros(a.shape[2])
    squares = means.copy()
    for lo in range(0, len(a), 48):
        part = a[lo : lo + 48]
        means += part.sum(axis=(0, 1), dtype="d")
        squares += np.square(part).sum(axis=(0, 1), dtype="d")
    means /= len(x) * WIDTH
    sd = np.sqrt(np.maximum(1e-8, squares / (len(x) * WIDTH) - means**2))
    np.savez(SCALE, mean=means.astype("f"), sd=sd.astype("f"))
    del x
    marked = np.zeros(a.shape[:2], "i1")
    rows, cols = np.nonzero(y >= 0)
    marked[rows, y[rows, cols]] = 1
    par = dict(
        depth=6,
        learning_rate=0.1,
        l2_leaf_reg=6.0,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
        border_count=128,
    )
    extent = CatBoostClassifier(iterations=100, **par)
    extent.fit(summary(a), marked.sum(1))
    np.testing.assert_array_equal(extent.classes_, np.arange(1, MAX + 1))
    extent.save_model(str(HOPS))
    start = time.perf_counter()
    print("counts", len(a), round(start - t0, 2), flush=True)
    cb = CatBoostClassifier(iterations=230, **par)
    cb.fit(a.reshape(-1, a.shape[-1]), marked.ravel())
    cb.save_model(str(TREE))
    out = [
        dict(model="count", n=len(a), seconds=start - t0, size=HOPS.stat().st_size),
        dict(
            model="tree",
            n=marked.size,
            seconds=time.perf_counter() - start,
            size=TREE.stat().st_size,
        ),
    ]
    write("path_trees", out)
    print(out, flush=True)


def neural(kinds, n_books=16, batch=32, threads=2):
    import torch

    from src.path_learning import Network, direct_loss, loss

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    use = n_books == 16
    x, y, channels, order, _ = collect(True, n_books)
    if use:
        with np.load(SCALE) as z:
            mean, sd = z["mean"], z["sd"]
    else:
        mean, sd = x.astype("f").mean((0, 1)), np.maximum(1e-4, x.astype("f").std((0, 1)))
    data = torch.from_numpy(x)
    tokens = torch.from_numpy(channels)
    perm = torch.from_numpy(order)
    mu, sigma = torch.from_numpy(mean), torch.from_numpy(sd)
    count = torch.from_numpy((y >= 0).sum(1))
    labels = torch.from_numpy(np.maximum(y, 0))
    print("samples", len(x), "count", count.bincount().tolist(), flush=True)
    for kind in kinds:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        net = Network(x.shape[-1], kind)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        report = []
        elapsed = 0.0
        for epoch in range(1, (EPOCHS[-1] if use else 2) + 1):
            t = time.perf_counter()
            net.train()
            accum = 0.0
            norms = 0.0
            chosen = rng.permutation(len(data))
            for top in range(0, len(data), batch):
                sl = chosen[top : top + batch]
                values = ((data[sl].float() - mu) / sigma).clamp_(-6, 6)
                p, v = net(values, tokens[sl], perm[sl])
                job = direct_loss if kind == "direct" else loss
                obj = (
                    job(p, labels[sl], count[sl])
                    if kind == "direct"
                    else job(p, v, labels[sl], count[sl])
                )
                opt.zero_grad(set_to_none=True)
                obj.mean().backward()
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
                opt.step()
                accum += float(obj.detach().sum())
                norms += float(grad) * len(sl)
            duration = time.perf_counter() - t
            elapsed += duration
            entry = dict(
                mode=kind,
                n=len(data),
                parameters=sum(z.numel() for z in net.parameters()),
                epoch=epoch,
                nll=accum / len(data),
                grad=norms / len(data),
                seconds=duration,
                sum_seconds=elapsed,
                bytes=0,
            )
            if epoch in EPOCHS and use:
                dest = model(kind, epoch)
                np.savez(dest, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})
                entry["bytes"] = dest.stat().st_size
            report.append(entry)
            if use:
                write("path_train_" + kind, report)
            print(kind, epoch, round(entry["nll"], 5), round(duration, 2), flush=True)
            if epoch in (8, 16, 23):
                for group in opt.param_groups:
                    group["lr"] *= 0.6


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modes", nargs="+", choices=["trees", "smoke", *KINDS])
    parser.add_argument("--threads", type=int, default=2)
    a = parser.parse_args()
    if a.modes == ["trees"]:
        trees()
    elif a.modes == ["smoke"]:
        neural(KINDS, n_books=1, threads=a.threads)
    else:
        neural(a.modes, threads=a.threads)
