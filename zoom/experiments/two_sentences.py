"""Conditional sentence labels come from training supports, never from test examples."""

import sys
from time import perf_counter

import numpy as np

from src.two_sentences import conditional
from src.two_titles import Network
from src.twowiki import HOME

from .common import write
from .two_titles import part, tasks, train


def home(release):
    return HOME / ("sentences" if release == "apr" else release + "-sentences")


def prepare(release="apr"):
    root = home(release)
    root.mkdir(exist_ok=True)
    total = 0
    start = perf_counter()
    x, y, batch = [], [], []

    def flush(h):
        path = root / f"sents-{h:03}.npz"
        tmp = path.with_suffix(".temporary.npz")
        np.savez_compressed(
            tmp, x=np.concatenate(x), y=np.concatenate(y), bucket=np.concatenate(batch)
        )
        tmp.replace(path)
        x.clear()
        y.clear()
        batch.clear()

    idx = 0
    skip = 0
    for q, key in tasks("train", release=release):
        net = Network(q)
        true = {t for t, _ in key}
        if len(true) < 2 or not true.issubset(net.names):
            skip += 1
            continue
        proposed = tuple(i for i, t in enumerate(net.names) if t in true)
        f, ids = conditional(net, proposed)
        x.append(f.astype("f2"))
        y.append(np.array([a in key for a in ids], "i"))
        batch.append(np.full(len(ids), part(q), "u1"))
        total += len(ids)
        if len(x) == 4096:
            flush(idx)
            idx += 1
            print(idx, total, skip, round(perf_counter() - start, 3), flush=True)
    if x:
        flush(idx)
    print("ready", total, skip, round(perf_counter() - start, 3))


def fit(use, release="apr"):
    paths = sorted(home(release).glob("sents-???.npz"))
    b = 27 if use == "fit" else 10
    qty = 0
    for path in paths:
        with np.load(path) as a:
            qty += np.sum(a["bucket"] >= b)
    y = np.empty(qty, "i")
    i = 0
    for path in paths:
        with np.load(path) as a:
            ok = a["bucket"] >= b
            f = a["x"][ok]
            j = i + len(f)
            if not i:
                x = np.empty((qty, f.shape[1]), "f", order="F")
            x[i:j] = f
            y[i:j] = a["y"][ok]
            i = j
    if i != qty or not i or not np.isfinite(x.min()) or not np.isfinite(x.max()):
        raise ValueError("Check inputs")
    tag = use if release == "apr" else f"{release}-{use}"
    model = train(x, y, "sent-" + tag, 650, 7, 0.13, 7131)
    write("twowiki_sentences_" + tag.replace("-", "_"), [model])


if __name__ == "__main__":
    release = "apr"
    for job in sys.argv[1:]:
        if job in ("apr", "dec"):
            release = job
        elif job == "gather":
            prepare(release)
        elif job in ("fit", "train"):
            fit(job, release)
        else:
            raise ValueError(job)
