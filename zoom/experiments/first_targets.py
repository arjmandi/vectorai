"""Alternative training signals. No test or validation labels enter this script's output."""

import time

import numpy as np

from src.accounts import WORDS
from src.draft import links, normalize

from .accounts_data import HOME, inputs
from .common import write


def run():
    dataset = inputs()[0]["train"]
    folder = HOME / "first"
    folder.mkdir(exist_ok=True, parents=True)
    stats = []
    start = time.perf_counter()
    for j in range(0, len(dataset), 64):
        rows = dataset[j : j + 64]
        target = []
        sizes = []
        for text, refs in rows:
            terms = normalize(text)
            y = []
            for ref in refs:
                if not ref:
                    y.append(np.zeros((len(terms), 4)))
                else:
                    y.append(links(terms, WORDS.findall(ref.lower())).scores)
            target.append(np.stack(y, 1))
            sizes.append(len(terms))
        pts = np.r_[0, np.cumsum(sizes)]
        with np.load(HOME / "phrases" / f"full-train-{j}.npz") as f:
            assert np.array_equal(f["ptr"], pts)
            assert np.array_equal(f["y"][:, :, 3], np.vstack(target)[:, :, 3])
        np.savez(folder / f"labels-{j}.npz", ptr=pts, y=np.vstack(target).astype("f2"))
        stats.append(
            dict(start=j, rows=len(sizes), words=int(pts[-1]), seconds=time.perf_counter() - start)
        )
        if j % 640 == 0:
            print(stats[-1], flush=True)
    write("first_targets", stats)


if __name__ == "__main__":
    run()
