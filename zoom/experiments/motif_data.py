"""Write single-request inputs before fitting the shared-term experiment."""

import sys
import time

import numpy as np

from src.data import CACHE, OUT
from src.motifs import SIZE, Material, truth

from .common import write
from .race_data import Volume
from .volume_data import gold, titles

HOME = CACHE / "motifs"
SAVE = OUT / "motifs"


def location(j):
    return HOME / f"book-{j}.npz"


def fit_data(j):
    return HOME / f"teach-{j}.npz"


def inputs(j):
    t = time.perf_counter()
    v = Volume(j)
    a = time.perf_counter()
    d = Material.from_text(v.x["docs"])
    b = time.perf_counter()
    records = []
    for question, ids, logits in zip(v.x["questions"], v.ids, v.prior, strict=True):
        records.append(d.search(question, ids, logits))
    keep, features, present, mask = [np.stack(v0) for v0 in zip(*records, strict=True)]
    assert keep.shape == (v.n, SIZE) and mask.shape == (v.n, SIZE, 512)
    c = time.perf_counter()
    np.savez(
        location(j),
        ids=v.ids,
        logits=v.prior,
        words=v.words[v.ids],
        keep=keep,
        features=features,
        present=present,
        match=np.packbits(mask, axis=2),
    )
    stop = time.perf_counter()
    info = dict(
        book=j,
        questions=v.n,
        docs=len(v.words),
        terms=len(d.dictionary.index),
        features=features.shape[2],
        load=a - t,
        dictionary=b - a,
        questions_s=c - b,
        save=stop - c,
        bytes=location(j).stat().st_size,
    )
    if j in titles("train"):
        y = gold(j)
        teach = []
        for i, labels in enumerate(y["target"]):
            address = [y["aligned"][k] for k in labels]
            if any(len(z) != 1 for z in address):
                continue
            doc = np.array([z[0] for z in address], "i")
            a1, a2, m = truth(d.dictionary.count, keep[i], doc)
            pos = np.isin(v.ids[i], doc)
            teach.append((i, len(doc), pos, a1, a2, m))
        loc, k, hits, shared, related, num = [np.stack(v0) for v0 in zip(*teach, strict=True)]
        np.savez(fit_data(j), loc=loc, k=k, hit=hits, shared=shared, related=related, nterms=num)
        info.update(
            examples=len(loc),
            four=(k == 4).sum(),
            common_four=((k == 4) & (num > 0)).sum(),
            covered_four=((k == 4) & (shared & present[loc]).any(1)).sum(),
        )
    return info


def build(part):
    HOME.mkdir(exist_ok=True)
    stats = []
    for j in titles(part):
        info = inputs(j)
        print(
            j,
            info["questions"],
            round(info["questions_s"], 2),
            info.get("covered_four"),
            flush=True,
        )
        stats.append(info)
        write(f"motif_data_{part}", stats)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        build(job)
