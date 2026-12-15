"""Independent pre-read facts and tables of charged replies for counterfactual evaluation."""

import sys
import time

import numpy as np

from src.data import CACHE

from .aperture_eval import HOME
from .common import score, write
from .crop_eval import Crops

ROOT = CACHE / "checks"
WIDTHS = ("w64", "w96", "w128", "full")
FEE = np.array([64, 96, 128, 384])


def archive(split, side):
    return ROOT / f"{split}-{side}.npz"


def inventory(split):
    earlier = Crops(split, "main")
    t = earlier.t
    with np.load(HOME / f"{split}_main_anchors.npz") as f:
        assert np.array_equal(f["ids"][t.rows], t.ids)
        x = f["raw"][t.rows]
    with np.load(HOME / f"{split}_query.npz") as f:
        question = np.diff(f["ptr"])[t.rows]
        starts = f["ptr"][t.rows]
        lead = f["ids"][starts]
    with np.load(HOME / f"{split}_doc.npz") as f:
        ptr, offset, tokens = f["ptr"], f["slots"], f["ids"]
    lengths = np.diff(ptr)[t.ids]
    limits = ptr[t.ids]
    first = limits + x[:, :, 0].astype(int)
    last = limits + x[:, :, 1].astype(int) - 1
    assert (first >= limits).all() and (last < ptr[t.ids + 1]).all() and (last >= first).all()
    start = offset[first, 0]
    end = offset[last, 1]
    direct = np.zeros((*start.shape, 2), "f")
    for i, j in np.ndindex(t.ids.shape):
        word = t.data.docs[t.ids[i, j]][start[i, j] : end[i, j]]
        direct[i, j] = score(word, t.data.refs[t.rows[i]])
    raw = []
    grades = [direct]
    summary = []
    for mode in WIDTHS:
        earlier.change(mode)
        raw.append(t.o)
        grades.append(np.stack([t.em, t.f1], -1))
        z = t.o[..., 2] - 0.5 * t.o[..., 3]
        signed = (t.o[..., 0] == start) & (t.o[..., 1] == end)
        for col in (0, 1):
            take = t.hit == col
            summary.append(
                dict(
                    window=mode,
                    positive=col,
                    pairs=int(take.sum()),
                    peak=z[take].mean(),
                    gap=t.o[take, 4].mean(),
                    agree=signed[take].mean(),
                    f1=t.f1[take].mean(),
                    prior=direct[:, :, 1][take].mean(),
                )
            )
    raw = np.stack(raw, 2).astype("f")
    answer = np.stack(grades, 2).astype("f")
    fees = np.minimum(384, np.minimum(lengths[:, :, None], FEE) + question[:, None, None] + 3)
    difference = fees - raw[:, :, :, 6]
    print(split, int((difference != 0).sum()), difference.min(), difference.max(), flush=True)
    if np.any(difference):
        where = np.argwhere(difference != 0)[0]
        raise ValueError(f"Incorrect fee at {where}")
    inp = dict(
        rows=t.rows,
        prior=t.p,
        ids=t.ids,
        head=x,
        question=question,
        lengths=lengths,
        lead=lead,
        starts=start,
        ends=end,
        initial=tokens[first],
        last=tokens[last],
    )
    targets = dict(
        source=t.hit.astype("i"), grade=answer, cluster=np.unique(t.cluster, return_inverse=True)[1]
    )
    return inp, raw, targets, summary


def build(split):
    start = time.perf_counter()
    a, b, c, m = inventory(split)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(archive(split, "input"), **a)
    np.savez(archive(split, "paid"), replies=b)
    np.savez(archive(split, "target"), **c)
    print(split, len(a["ids"]), round(time.perf_counter() - start, 3), flush=True)
    write("value_inputs_" + split, m)


def get(split):
    with (
        np.load(archive(split, "input")) as u,
        np.load(archive(split, "paid")) as v,
        np.load(archive(split, "target")) as w,
    ):
        return dict(u), v["replies"], dict(w)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        assert split in ("tune", "check", "test", "adv")
        build(split)
