"""Passage-level and count classifiers for the public 2Wiki training partition."""

import sys
from itertools import islice
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.two_titles import Network
from src.twowiki import DIGEST, HOME, URL, rows, separated

from .common import write
from .fetch import download, sha


def part(q):
    return int(q.qid, 16) % 100


def selected(q, use):
    b = part(q)
    if use == "probe":
        return b < 5
    if use == "control":
        return 5 <= b < 10
    if use == "train":
        return 10 <= b
    if use == "stack":
        return 10 <= b < 27
    if use == "fit":
        return b >= 27
    if use == "dev":
        return True
    raise ValueError(use)


def december(split):
    import io
    import zipfile

    from src.twowiki import stream

    from .two_versions import DIGEST as expected
    from .two_versions import URL as link

    if split not in ("train", "dev"):
        raise ValueError(split)
    path = download(link, HOME / "dec.zip")
    if sha(path) != expected:
        raise ValueError("Check December release")
    with (
        zipfile.ZipFile(path) as z,
        z.open("data_ids/" + split + ".json") as raw,
        io.TextIOWrapper(raw, "utf8") as f,
    ):
        yield from stream(f)


def tasks(use, limit=None, release="apr"):
    if use not in ("train", "probe", "control", "fit", "stack", "dev"):
        raise ValueError("Check partition")

    iterator = {"apr": rows, "dec": december}[release]

    def source():
        for row in iterator("dev" if use == "dev" else "train"):
            q, key = separated(row)
            if selected(q, use):
                yield q, key

    return islice(source(), limit)


def raw_file():
    path = download(URL, HOME / "april7.zip")
    if sha(path) != DIGEST:
        raise ValueError("Unknown corpus")
    print("verified", DIGEST, flush=True)


def gather():
    raw_file()
    start = perf_counter()
    folder = HOME / "source"
    folder.mkdir(exist_ok=True)
    total = 0
    data = []

    def save(i, group):
        target = folder / f"titles-{i:03}.npz"
        cols = ["p", "docs", "size", "x", "y", "c", "n"]
        entries = {
            k: np.concatenate(values) if k in ("x", "y") else np.array(values)
            for k, values in zip(cols, zip(*group, strict=True), strict=True)
        }
        tmp = target.with_suffix(".temporary.npz")
        np.savez_compressed(tmp, **entries)
        tmp.replace(target)

    index = 0
    for q, key in tasks("train"):
        net = Network(q)
        f = net.features()
        names = {a for a, _ in key}
        gold = np.array([a in names for a in net.names], "i")
        if len(names) not in (2, 4):
            raise ValueError("Training title count outside model")
        data.append(
            (
                part(q),
                np.uint64(int(q.qid[:16], 16)),
                net.n,
                f,
                gold,
                net.count_features(),
                len(names),
            )
        )
        total += 1
        if len(data) == 4096:
            save(index, data)
            index += 1
            data.clear()
            print(index, total, round(perf_counter() - start, 3), flush=True)
    if data:
        save(index, data)
        index += 1
    print("ready", total, index, round(perf_counter() - start, 3), flush=True)


def make(use):
    paths = sorted((HOME / "source").glob("titles-???.npz"))
    qty = 0
    lengths = []
    for path in paths:
        with np.load(path) as a:
            z = a["size"]
            if use == "fit":
                z = z[a["p"] >= 27]
            qty += z.sum()
            lengths.extend(z)
    i = 0
    y = np.empty(qty, "i")
    c, n = [], []
    for path in paths:
        with np.load(path) as a:
            ok = a["p"] >= (27 if use == "fit" else 10)
            valid = np.repeat(ok, a["size"])
            f = a["x"][valid]
            j = i + len(f)
            if not i:
                x = np.empty((qty, f.shape[1]), "f", order="F")
            x[i:j] = f
            y[i:j] = a["y"][valid]
            c.append(a["c"][ok])
            n.append(a["n"][ok])
            i = j
    if i != qty or not len(lengths):
        raise ValueError("Incomplete feature files")
    return (x, y), (np.concatenate(c), np.concatenate(n))


def train(x, y, tag, steps, depth, rate, seed=7119):
    model = CatBoostClassifier(
        loss_function="Logloss",
        depth=depth,
        iterations=steps,
        learning_rate=rate,
        random_seed=seed,
        thread_count=2,
        allow_writing_files=False,
        verbose=100,
    )
    start = perf_counter()
    model.fit(x, y)
    seconds = perf_counter() - start
    path = HOME / f"{tag}.cbm"
    model.save_model(path)
    return dict(
        model=tag,
        n=len(y),
        features=x.shape[1],
        steps=steps,
        depth=depth,
        rate=rate,
        positives=int(y.sum()),
        bytes=path.stat().st_size,
        seconds=seconds,
    )


def fit(use):
    (x, y), (c, n) = make(use)
    rows = [
        train(c, (n == 4).astype("i"), f"count-{use}", 180, 5, 0.12),
        train(x, y, f"title-{use}", 450, 7, 0.13),
    ]
    write("twowiki_titles_" + use, rows)


def get(tag):
    return CatBoostClassifier().load_model(HOME / f"{tag}.cbm")


def predict(net, groups):
    sizes = [len(x) for x in groups]
    joined = np.concatenate(groups)
    values = net.predict(joined, prediction_type="RawFormulaVal", thread_count=2)
    return np.split(values, np.cumsum(sizes)[:-1])


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "gather":
            gather()
        elif job in ("train", "fit"):
            fit(job)
        else:
            raise ValueError(job)
