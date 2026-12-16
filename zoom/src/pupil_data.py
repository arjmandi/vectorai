"""Coordinate transfer between two different tokenizations of the same words."""

from dataclasses import dataclass

import numpy as np

from .enumeration import DIR, encode, records
from .pupil_law import MODES, Law
from .tally_data import batch
from .tally_io import identity

HOME = DIR / "pupil"
STAGES = (6, 9, 12)
SEED = 647281
TEACH = HOME / "teacher.npz"


def training(labeled):
    examples = [r for r in records("train", labeled=labeled) if not r.x.held]
    if len(examples) != 14116 or (not labeled and any(r.tags for r in examples)):
        raise ValueError("Check fitting data")
    return examples


def queries(split):
    if split == "reserve":
        out = [r for r in records("train", labeled=False) if r.x.held]
        n = 1574
    elif split == "valid":
        out = list(records("valid", labeled=False))
        n = 1959
    else:
        raise ValueError("Unknown observation group")
    if len(out) != n or any(r.tags for r in out):
        raise ValueError("Unexpected validation inputs")
    return out


def words(data):
    return [encode(r.x, verify=True) for r in data]


def weights(kind, epoch):
    if kind not in MODES or epoch not in range(1, 5):
        raise ValueError("Unknown snapshot")
    return HOME / f"{kind}-{epoch}.safetensors"


def outputs(split, kind, epoch):
    if split not in ("reserve", "valid"):
        raise ValueError("Check split")
    return HOME / (split + "-" + weights(kind, epoch).stem + ".npz")


def package(items, labels=None):
    rows = batch(items, labels)
    rows.ids[~rows.visible] = 0
    boundary = np.repeat([x.offset for x in items], [len(x.pieces) for x in items])
    segment = ((np.arange(rows.ids.shape[1])[None, :] >= boundary[:, None]) & rows.visible).astype(
        "i"
    )
    return (*rows.arrays(), segment)


@dataclass
class Memory:
    ptr: np.ndarray
    means: np.ndarray
    prior: np.ndarray
    entropy: np.ndarray

    @classmethod
    def from_scores(cls, ptr, scores, heads):
        if (
            ptr.ndim != 1
            or len(ptr) < 2
            or ptr[0]
            or np.any(np.diff(ptr) < 1)
            or scores.shape != (ptr[-1], 2)
            or heads.shape != (len(ptr) - 1, 4)
        ):
            raise ValueError("Missing or repeated source coordinates")
        means = np.empty((ptr[-1], 4, 2), "f")
        prior = np.empty((len(heads), 4), "f")
        entropy = np.empty_like(prior)
        for j, h in enumerate(heads):
            a, b = ptr[j : j + 2]
            law = Law.from_scores(scores[a:b])
            means[a:b] = law.means
            prior[j] = law.prior(h)
            entropy[j] = law.entropy
        return cls(ptr, means, prior, entropy)

    def verify(self, data):
        n = len(data)
        if (
            self.ptr.shape != (n + 1,)
            or self.ptr[0]
            or not np.array_equal(np.diff(self.ptr), [len(r.x.words) for r in data])
            or self.prior.shape != (n, 4)
            or self.entropy.shape != (n, 4)
            or self.means.shape != (self.ptr[-1], 4, 2)
            or not np.isfinite(self.entropy).all()
            or self.entropy.min() < 0
            or not np.all((0 <= self.prior) & (self.prior <= 1))
            or not np.allclose(self.prior.sum(1), 1)
            or not np.all((0 <= self.means) & (self.means <= 1))
        ):
            raise ValueError("Invalid teacher archive")
        allowed = np.arange(4)[None, :] <= np.diff(self.ptr)[:, None]
        if np.any(self.prior[~allowed]) or np.any(self.entropy[~allowed]):
            raise ValueError("Infeasible count event")
        return self

    def write(self, path, data, teacher):
        self.verify(data)
        tmp = path.with_suffix(".stage.npz")
        np.savez(tmp, **vars(self), teacher=teacher, inventory=identity(data))
        tmp.replace(path)

    @classmethod
    def load(cls, path, data, teacher):
        with np.load(path, allow_pickle=False) as t:
            if str(t["teacher"]) != teacher or str(t["inventory"]) != identity(data):
                raise ValueError("Teacher or request order changed")
            return cls(**{k: t[k] for k in cls.__dataclass_fields__}).verify(data)

    def select(self, g, valid):
        if len(valid) != len(g) or not np.array_equal(np.diff(self.ptr)[g], valid.sum(1)):
            raise ValueError("Incompatible teacher and student word counts")
        em = np.zeros((*valid.shape, 4, 2), "f")
        for i, j in enumerate(g):
            a, b = self.ptr[j : j + 2]
            em[i, : b - a] = self.means[a:b]
        return em, self.prior[g], self.entropy[g]
