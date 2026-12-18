"""Trainable reader's public inputs. Only the question and that view enter each call."""

from dataclasses import dataclass

import numpy as np

from .bluebell import paths
from .data import CACHE
from .guten import check
from .lilac import SPLITS
from .rowan_data import digest
from .sumac_data import table

HOME = CACHE / "myrtle"
BACKBONE = CACHE / "nli"
MODE = ("ordinary", "joint", "shuffle")


def origin():
    check(
        digest(BACKBONE / "model.safetensors")
        == "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e"
    )
    check(
        digest(BACKBONE / "tokenizer.json")
        == "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810"
    )
    check(
        digest(BACKBONE / "buckets.npy")
        == "d27d1bc872eee2d5b83f2570c63ebd1a23308a73090e7de8fd2d0419fa80df4c"
    )


def name(part):
    check(part in SPLITS)
    return HOME / (part + "_inputs.npz")


def encode(tokenizer, rows):
    ptr = [0]
    lookup = np.empty((len(rows), 4), "i")
    ids = []
    for j, item in enumerate(rows):
        distinct = {}
        for w, view in enumerate(paths(item)):
            s = view.rendered()
            if s not in distinct:
                v = tokenizer.encode(s, item.question).ids
                check(3 <= len(v) <= 512 and v[0] == 1 and v[-1] == 2 and v.count(2) >= 2)
                distinct[s] = len(ptr) - 1
                ids.extend(v)
                ptr.append(len(ids))
            lookup[j, w] = distinct[s]
    return dict(ids=np.array(ids, "i"), ptr=np.array(ptr, "i8"), lookup=lookup)


@dataclass
class Panel:
    ids: np.ndarray
    ptr: np.ndarray
    lookup: np.ndarray

    @classmethod
    def load(cls, part):
        (r,) = [x for x in table("myrtle_inputs") if x["part"] == part]
        check(digest(name(part)) == r["sha"])
        with np.load(name(part)) as f:
            p = cls(**dict(f))
        check(p.lookup.shape == (SPLITS[part][0], 4))
        check(np.array_equal(np.unique(p.lookup), np.arange(len(p.ptr) - 1)))
        check(p.ptr[0] == 0 and p.ptr[-1] == len(p.ids))
        check(p.length.min() >= 3 and p.length.max() <= 512)
        return p

    @property
    def length(self):
        return np.diff(self.ptr)

    def inputs(self, ix, unit=8):
        ix = np.asarray(ix)
        check(ix.ndim == 1 and ix.min() >= 0 and ix.max() + 1 < len(self.ptr))
        lengths = self.ptr[ix + 1] - self.ptr[ix]
        w = (lengths.max() + unit - 1) // unit * unit
        x = np.arange(w)[None, :]
        mask = x < lengths[:, None]
        ids = self.ids[self.ptr[ix, None] + np.where(mask, x, 0)]
        return np.where(mask, ids, 0), mask
