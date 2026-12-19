"""Training-only dictionaries, calibration probes, and their fixed wire format."""

import csv
import struct
import time
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .edge_data import digest
from .vertex_bits import open_seal, seal
from .vertex_data import (
    FOLDER,
    RESULTS,
    D,
    catalogue,
    load,
    ptr,
    titles,
)
from .vertex_support import combine

V = 30522
FORMAT = struct.Struct("<8sI")
MAGIC = b"VATLAS01"
SEED = 68172
BANK = FOLDER / "atlas.bin"
DIRECTIONS = FOLDER / "directions.npy"
# Fixed wire-format sizes. Shared rows are never copied into book packets.
SIZE = FORMAT.size + 2 * V * D + 4 * (6 * D + 2 * D * D) + 32


def ids(b):
    split = next(name for name in ("train", "val", "test") if b in titles(name))
    fn = RESULTS / f"vertices_{split}_codes.csv"
    with fn.open() as f:
        rows = {int(r["book"]): r for r in csv.DictReader(f)}
    file = FOLDER / f"ids-{b}.npy"
    if int(rows[b]["positions"]) != ptr(b)[-1] or digest(file) != rows[b]["record"]:
        raise ValueError("Wrong masked origin")
    return np.load(file, allow_pickle=False)


def components(cov):
    s, m = np.linalg.eigh(cov)
    order = np.argsort(-s, kind="stable")
    m = m[:, order]
    # Remove the arbitrary sign ambiguity of each axis.
    flip = np.sign(m[np.argmax(np.abs(m), axis=0), np.arange(D)])
    return m * flip[None, :], np.maximum(s[order], 1e-14)


@dataclass
class Atlas:
    table: np.ndarray
    anchor: np.ndarray
    marker: np.ndarray
    axis: np.ndarray
    mean: np.ndarray
    multipliers: np.ndarray
    tangent: np.ndarray
    rotate: np.ndarray
    context: np.ndarray

    def export(self):
        if self.table.shape != (V, D):
            raise ValueError("Wrong dictionary size")
        parts = [FORMAT.pack(MAGIC, D), self.table.astype("<f2").tobytes()]
        for x in (
            self.anchor,
            self.marker,
            self.axis,
            self.mean,
            self.multipliers,
            self.tangent,
            self.rotate,
            self.context,
        ):
            parts.append(x.astype("<f4").tobytes())
        raw = seal(b"".join(parts))
        if len(raw) != SIZE:
            raise ValueError("Bad atlas size")
        return raw

    @property
    def key(self):
        return sha256(self.export()).digest()

    @classmethod
    def read(cls, raw):
        if len(raw) != SIZE:
            raise ValueError("Wrong size")
        r = open_seal(raw)
        if FORMAT.unpack(r.take(FORMAT.size)) != (MAGIC, D):
            raise ValueError("Unexpected shared format")
        v = cls(
            r.array("<f2", V * D).reshape(V, D).astype("f"),
            *(r.array("<f4", D) for _ in range(6)),
            *(r.array("<f4", D * D).reshape(D, D) for _ in range(2)),
        )
        r.finish()
        if (
            v.multipliers.min() <= 0
            or v.tangent.min() <= 0
            or abs(np.linalg.norm(v.axis) - 1) > 1e-5
            or np.max(np.abs(v.table)) > 3
            or np.max(np.abs(v.rotate.T @ v.rotate - np.eye(D))) > 1e-5
            or np.max(np.abs(v.context.T @ v.context - np.eye(D))) > 1e-5
        ):
            raise ValueError("Check geometry of dictionary")
        return v


def fit(train, log=None):
    if not train or not set(train).issubset(set(titles("train"))) or len(train) != len(set(train)):
        raise ValueError("Use distinct training sources only")
    size = catalogue()
    counts = np.zeros(V, np.int64)
    means = np.zeros((V, D))
    sums = np.zeros((2, D))
    gram = np.zeros((D, D))
    total = ng = 0
    q = []
    for b in train:
        start = time.perf_counter()
        data = combine(load(b), ptr(b), ids(b))
        means[data.codes] += data.rate[:, None] * data.vectors
        counts[data.codes] += data.rate
        sums[0] += data.anchor.sum(0, dtype=float)
        sums[1] += data.marker.sum(0, dtype=float)
        ng += len(data.anchor)
        # Within-type, within-book variation. The local mean is the zero point.
        for j in range(0, len(data.slots), 24576):
            sl = slice(j, j + 24576)
            u = data.individual[sl].astype(float) - data.vectors[data.slots[sl]]
            gram += u.T @ u
        total += len(data.slots)
        q.append(load(b, "ask"))
        if len(q[-1]) != size[b]["n"]:
            raise ValueError("Unexpected directions")
        if log is not None:
            log(
                b,
                len(q[-1]),
                int(data.rate.sum()),
                len(data.vectors),
                len(data.slots),
                time.perf_counter() - start,
            )
    table = means / np.maximum(counts[:, None], 1)
    pool = np.concatenate(q, axis=0)
    pool = pool[np.random.default_rng(SEED).permutation(len(pool))]
    # All writers use the same calibration geometry and nested samples.
    a = pool.mean(1, dtype=float)
    mu = a.mean(0)
    axis = mu / np.linalg.norm(mu)
    cov = np.cov(a, rowvar=False)
    rotate, eig = components(cov)
    multipliers = (eig / np.mean(eig)) ** 0.35
    context, var = components(gram / total)
    atlas = Atlas(
        table, sums[0] / ng, sums[1] / ng, axis, mu, multipliers, np.sqrt(var), rotate, context
    )
    return Atlas.read(atlas.export()), pool, counts


def calibrate(mean, responses, prior, ridge):
    """Fit one affine correction per passage. All means and solves use binary64."""
    if (
        mean.ndim != 2
        or mean.shape[1] != D
        or responses.ndim != 2
        or len(mean) != len(responses)
        or prior.shape != (responses.shape[1], D)
        or len(mean) < 2
        or ridge <= 0
        or not np.isfinite(ridge)
    ):
        raise ValueError("Invalid calibration")
    mu = np.mean(mean, 0, dtype=float)
    x = mean.astype(float) - mu
    bias = np.mean(responses, 0, dtype=float)
    gram = x.T @ x
    strength = ridge * np.trace(gram) / D
    if strength <= 0:
        raise ValueError("Degenerate directions")
    slopes = np.linalg.solve(
        gram + np.eye(D) * strength, x.T @ (responses - bias) + strength * prior.T
    ).T
    return slopes, bias, mu
