import sys
import time

import numpy as np
import pyarrow.parquet as pq

from src.bridges import features
from src.data import CACHE, key

from .common import write


def examples(split):
    src = (
        [CACHE / "hotpot.parquet"]
        if split == "test"
        else [CACHE / (f"hotpot_train{i}.parquet") for i in [0, 1]]
    )
    allids = sorted(
        [row for p in src for row in pq.read_table(p, columns=["id"])["id"].to_pylist()], key=key
    )
    use = {
        "fit": (0, 12288),
        "tune": (12288, 14336),
        "residual": (14336, 59392),
        "hold": (59392, len(allids)),
        "test": (0, len(allids)),
    }[split]
    selected = set(allids[slice(*use)])
    for path in src:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=128, columns=["id", "question", "context", "supporting_facts", "type"]
        ):
            valid = [i for i, t in enumerate(batch.column("id").to_pylist()) if t in selected]
            if not valid:
                continue
            for d in batch.take(valid).to_pylist():
                titles = d["context"]["title"]
                sents = d["context"]["sentences"]
                order = sorted(range(len(titles)), key=lambda i: key(titles[i]))
                titles = [titles[i] for i in order]
                bodies = [" ".join(t.strip() for t in sents[i]) for i in order]
                gold = set(d["supporting_facts"]["title"])
                assert len(gold) == 2 and len(titles) == len(set(titles)) and gold.issubset(titles)
                yield dict(
                    id=d["id"],
                    q=d["question"],
                    docs=bodies,
                    titles=titles,
                    gold=[int(t in gold) for t in titles],
                    category=d["type"],
                )


def build(split):
    # Store separate matrices to avoid holding full pair data in working memory.
    features_path = CACHE / f"hot-{split}.npz"
    if features_path.exists():
        return
    people = []
    buf = []
    paths = []
    t0 = time.perf_counter()
    for i, r in enumerate(examples(split)):
        node, pair, link, ij = features(r["q"], r["titles"], r["docs"])
        y = np.array(r["gold"], "i1")
        buf.append((node, pair, link, ij.astype("i1"), y, y[ij].min(1)))
        people.append(
            dict(id=r["id"], category=r["category"], qhash=key(r["q"]), n=len(node), pairs=len(ij))
        )
        if len(buf) >= 512:
            path = CACHE / f"hot-{split}_{i}.npz"
            paths.append(path)
            np.savez(
                path,
                **{
                    name: np.concatenate([v[k] for v in buf])
                    for k, name in enumerate(["node", "pair", "link", "ij", "y", "label"])
                },
            )
            print(split, i, round(time.perf_counter() - t0, 2), flush=True)
            buf = []
    names = ["node", "pair", "link", "ij", "y", "label"]
    if buf:
        path = CACHE / f"hot-{split}_tail.npz"
        paths.append(path)
        np.savez(
            path, **{name: np.concatenate([v[k] for v in buf]) for k, name in enumerate(names)}
        )
    final = {name: np.concatenate([np.load(p)[name] for p in paths]) for name in names}
    np.savez(features_path, **final, n=[u["n"] for u in people], m=[u["pairs"] for u in people])
    write("hot_" + split + "_ids", people)
    print(split, len(people), final["node"].shape, final["pair"].shape, flush=True)
    for p in paths:
        p.unlink()


if __name__ == "__main__":
    for s in sys.argv[1:]:
        build(s)
