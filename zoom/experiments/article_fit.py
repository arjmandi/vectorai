"""Train two sentence heads. No document on which these heads fit trains the next stage."""

import argparse
import time

import numpy as np
from catboost import CatBoostRegressor
from rapidfuzz.distance import LCSseq

from src.data import CACHE, OUT
from src.discourse import features, geometry
from src.outlines import Outline
from src.overview import tokens
from src.views import order

from .common import write
from .scidata import load

TRAIN = [f"reading_fit{i}" for i in [1, 2, 3]]
RANK = ["article_rank1", "article_rank2"]
CHOICE = ["article_select1", "article_select2"]
AUDIT = ["article_unseen", "article_outside", "article_transfer"]


def chunks(parts, ready=False, wait=False):
    for part in parts:
        docs = load(part)
        for offset in range(0, len(docs), 12):
            path = CACHE / "article" / f"{part}_{offset}.npz"
            if ready and not path.exists():
                continue
            if wait:
                until = time.time() + 5400
                while not path.exists() and time.time() < until:
                    time.sleep(8)
            yield part, offset, docs[offset : offset + 12], path


def from_cache(rows, path):
    with np.load(path) as a:
        assert np.array_equal(a["ids"], [r["id"] for r in rows])
        x = a["x"].astype("f")
        for r, i, j in zip(rows, a["start"][:-1], a["start"][1:], strict=True):
            assert j - i - 1 == len(r["sentences"])
            yield r, x[i:j]


def gold(seq, targets):
    t = [tokens(label) for label in targets]
    # At short length the actual one-sentence LCS F1 is the target.
    # Longer displays combine many sentences. Approximate a marginal gain
    # per discounted unit of cost and let the next stage predict whole-view F1.
    label = np.array([[LCSseq.similarity(s, z) for z in t] for s in seq], dtype="f")
    lengths = np.array(list(map(len, seq)), dtype="f")
    label[:, 0] *= 2.0 / np.maximum(lengths + len(t[0]), 1.0)
    label[:, 1:] /= (lengths[:, None] + 5.0) ** 0.78
    return label


def subset(f, seed):
    n = len(f["lens"])
    pick = [order(f["first_joint"][:, i])[:13] for i in range(3)]
    pick += [
        np.arange(min(n, 8)),
        np.arange(max(n - 6, 0), n),
        np.random.default_rng(seed).permutation(n)[:32],
    ]
    if "layout_run" in f:
        pick.append(np.arange(*f["layout_run"]))
    return np.unique(np.concatenate(pick))


def prepare(ready=False, wait=False):
    writer = Outline(False)
    start = time.perf_counter()
    files = []
    for part, lo, rows, path in chunks(TRAIN, ready, wait):
        file = CACHE / "article" / f"sal_{part}_{lo}.npz"
        files.append(file)
        if file.exists():
            continue
        data = []
        for i, (r, emb) in enumerate(from_cache(rows, path)):
            _, f, _ = writer.compile(r["sentences"], r["title"])
            geo = geometry(f, emb)
            take = subset(f, lo + i + 33)
            x = features(geo, "field")[take].astype("f")
            y = gold(f["seq"], r["targets"])[take]
            data.append((x, y, np.full(len(y), 1.0 / len(y), dtype="f")))
        a, b, c = (np.concatenate(items) for items in zip(*data, strict=True))
        assert np.isfinite(a).all() and np.isfinite(b).all()
        temp = file.with_suffix(".temporary.npz")
        np.savez(temp, x=a, y=b, w=c, cut=geo["local"].shape[1])
        temp.replace(file)
        if lo % 96 == 0:
            print("sentences", part, lo, round(time.perf_counter() - start, 1), flush=True)
    return files


def train(files, threads=3):
    all_x, all_y, all_w = [], [], []
    for file in files:
        with np.load(file) as s:
            all_x.append(s["x"])
            all_y.append(s["y"])
            all_w.append(s["w"])
            cut = int(s["cut"])
    assert len(files) == sum(1 for _ in chunks(TRAIN))
    x, y, w = [np.concatenate(a) for a in [all_x, all_y, all_w]]
    del all_x, all_y, all_w
    log = []
    for mode, c in [("local", cut), ("field", x.shape[1])]:
        for j in range(3):
            tic = time.perf_counter()
            model = CatBoostRegressor(
                iterations=410,
                depth=7,
                learning_rate=0.082,
                random_seed=962 + j,
                thread_count=threads,
                allow_writing_files=False,
                verbose=False,
            )
            model.fit(x[:, :c], y[:, j], sample_weight=w / w.mean())
            path = OUT / f"discourse-{mode}-{j}.cbm"
            model.save_model(str(path))
            log.append(
                dict(
                    kind=mode,
                    resolution=j,
                    features=c,
                    sentences=len(x),
                    train_s=time.perf_counter() - tic,
                    bytes=path.stat().st_size,
                )
            )
            write("discourse_training", log)
            print(log[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ready", action="store_true")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    files = prepare(args.ready, args.wait)
    if not args.ready:
        train(files, args.threads)
