"""Re-estimate whole-view ROUGE-L on independent training papers with and without transport."""

import argparse
import time

import numpy as np
from catboost import CatBoostRegressor

from src.data import CACHE, OUT
from src.refraction import Writer, stack
from src.views import order

from .article_fit import RANK, chunks, from_cache
from .common import write
from .potential_fit import rewards


def prepare(ready=False, wait=False):
    net = Writer(False)
    start = time.perf_counter()
    files = []
    for part, lo, rows, path in chunks(RANK, ready, wait):
        file = CACHE / "article" / f"rank_{part}_{lo}.npz"
        files.append(file)
        if file.exists():
            continue
        rng = np.random.default_rng(744 + lo)
        tables = {name + str(j): [] for j in range(3) for name in ["local", "field", "reward", "w"]}
        for r, emb in from_cache(rows, path):
            g, f, geo, base, _ = net.prepare(r["sentences"], r["title"], emb)
            weights = stack(base)
            subsets = []
            for j, states in enumerate(g.vertices):
                if len(states) > 145:
                    ix = np.unique(np.r_[order(weights[j])[:75], rng.permutation(len(states))[:91]])
                else:
                    ix = np.arange(len(states))
                subsets.append(ix)
                y = rewards(f["seq"], [states[i] for i in ix], r["targets"][j])
                tables[f"reward{j}"].append(y - y.mean())
                tables[f"w{j}"].append(np.full(len(y), 1.0 / len(y), dtype="f"))
            for mode in ["local", "field"]:
                for j, a in enumerate(net.matrices(g, f, geo, base, mode)):
                    tables[f"{mode}{j}"].append(a[subsets[j]])
        tmp = file.with_suffix(".temporary.npz")
        np.savez(tmp, **{k: np.concatenate(v) for k, v in tables.items()})
        tmp.replace(file)
        if lo % 48 == 0:
            print("prepare", part, lo, round(time.perf_counter() - start, 1), flush=True)
    return files


def train(files, threads):
    assert len(files) == sum(1 for _ in chunks(RANK))
    log = []
    for mode in ["local", "field"]:
        for j in range(3):
            tic = time.perf_counter()
            xx, yy, ww = [], [], []
            for p in files:
                with np.load(p) as data:
                    xx.append(data[f"{mode}{j}"])
                    yy.append(data[f"reward{j}"])
                    ww.append(data[f"w{j}"])
            x, y, w = (np.concatenate(a) for a in [xx, yy, ww])
            del xx, yy, ww
            assert np.isfinite(x).all()
            m = CatBoostRegressor(
                iterations=350,
                depth=7,
                learning_rate=0.071,
                random_seed=200 + j,
                thread_count=threads,
                allow_writing_files=False,
                verbose=False,
            )
            m.fit(x, y, sample_weight=w / w.mean())
            path = OUT / f"article-{mode}-{j}.cbm"
            m.save_model(str(path))
            log.append(
                dict(
                    mode=mode,
                    resolution=j,
                    views=len(y),
                    features=x.shape[1],
                    train_s=time.perf_counter() - tic,
                    bytes=path.stat().st_size,
                )
            )
            write("article_training", log)
            print(log[-1], flush=True)
            del x, y, w, m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    p.add_argument("--ready", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    files = prepare(args.ready, args.wait)
    if not args.ready:
        train(files, args.threads)
