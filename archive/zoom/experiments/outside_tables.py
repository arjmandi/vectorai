"""Separate pre-read facts, purchased numerical summaries and reference scoring."""

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256

import numpy as np

from src.data import CACHE, squad
from src.edge_data import digest
from src.outside_data import HOME, STAGES, WIDTHS
from src.outside_price import opening
from src.outside_set import prepared, source
from src.vertex_study import verify

from .common import score
from .outside_read import CALIBRATE, file, records


def table(panel):
    if panel not in CALIBRATE:
        raise ValueError("Only policy-design traffic")
    with np.load(CACHE / "checks" / f"{panel}-input.npz") as f, np.load(prepared(panel)) as g:
        a = {k: f[k] for k in f}
        if not np.array_equal(a["rows"], g["rows"]) or not np.array_equal(a["ids"], g["pairs"]):
            raise ArithmeticError("Address source mismatch")
        a["former"] = a["head"]
        a["head"] = g["head"]
        a["shifts"] = g["starts"].reshape(*a["ids"].shape, len(WIDTHS))
    with np.load(source(panel, "doc")) as f:
        ids = a["ids"]
        if np.any(a["lengths"] != np.diff(f["ptr"])[ids]):
            raise ValueError("Wrong length")
        lo = a["head"][:, :, 0].astype(int) + f["ptr"][ids]
        hi = a["head"][:, :, 1].astype(int) + f["ptr"][ids] - 1
        if np.any(lo > hi) or np.any(lo < f["ptr"][ids]) or np.any(hi >= f["ptr"][ids + 1]):
            raise ArithmeticError("Invalid pointer")
        a.update(
            starts=f["slots"][lo, 0],
            ends=f["slots"][hi, 1],
            initial=f["ids"][lo],
            last=f["ids"][hi],
        )
    return a


@dataclass
class Reply:
    scores: np.ndarray
    begin: np.ndarray
    end: np.ndarray


def read(panel, kind, width):
    verify("OUTSIDE-READ-" + kind.upper() + ".sha256")
    rows = records("read_" + kind)
    (row,) = [i for i in rows if i["panel"] == panel and int(i["width"]) == width]
    path = file(panel, kind, width)
    if row["sha256"] != digest(path):
        raise ValueError("Check evaluation inputs")
    with np.load(path) as f:
        n = int(row["pairs"]) // 8
        stages = (12,) if kind == "original" else STAGES
        s = f["scores"].reshape(n, 8, len(stages), int(row["columns"]))
        b = f["starts"].reshape(n, 8, len(stages))
        e = f["ends"].reshape(b.shape)
    return {d: Reply(s[:, :, j], b[:, :, j], e[:, :, j]) for j, d in enumerate(stages)}


def whole(panel):
    with np.load(CACHE / "checks" / f"{panel}-paid.npz") as f:
        f = f["replies"][:, :, -1]
    return Reply(f, f[:, :, 0].astype(int), f[:, :, 1].astype(int))


def address(a):
    return Reply(a["head"], a["starts"], a["ends"])


def identity(*arrays):
    h = sha256()
    for a in arrays:
        b = np.ascontiguousarray(a)
        h.update(str((b.shape, b.dtype.str)).encode())
        h.update(b.view("u1"))
    return h.hexdigest()


class Review:
    """Reference access belongs only on the grading side."""

    def __init__(self, panel):
        self.panel = panel
        self.a = a = table(panel)
        self.truth = t = squad(panel)
        ids = a["ids"]
        self.rows = r = a["rows"]
        self.i = np.arange(len(r))
        self.hit = ids == t.labels[r, None]
        self.cluster = t.cluster[r]
        self.order = opening(a["prior"], a["head"][:, :, 2])
        self.old = opening(a["prior"], a["former"][:, :, 2])
        self.late = self.hit[:, 3:].any(1)
        self.hard = np.take_along_axis(self.hit, self.old, axis=1)[:, 3:].any(1)
        self.new = np.take_along_axis(self.hit, self.order, axis=1)[:, 3:].any(1)
        self.orig = whole(panel)
        with np.load(source(panel, "labels")) as f:
            if np.any(f["labels"][r] != t.labels[r]):
                raise ArithmeticError("Wrong source")
            self.bounds = f["bounds"][r]
        with np.load(source(panel, "doc")) as f:
            self.ptr, self.slots = f["ptr"], f["slots"]
        self.saved = {}
        with np.load(CACHE / "checks" / f"{panel}-target.npz") as f:
            if not np.array_equal(f["source"], self.hit):
                raise ArithmeticError("Archive hit mismatch")
            self.expected = f["grade"][:, :, -1]

    def grade(self, reply):
        docs = self.truth.docs
        refs = self.truth.refs
        saved = self.saved

        def exact(q, j, lo, hi):
            key = (q, j, lo, hi)
            if key not in saved:
                if not 0 <= lo < hi <= len(docs[j]):
                    raise ValueError("Passage address outside source")
                saved[key] = score(docs[j][lo:hi], refs[q])
            return saved[key]

        return np.asarray(
            [
                exact(q, j, a, b)
                for q, j, a, b in zip(
                    np.repeat(self.rows, 8),
                    self.a["ids"].ravel(),
                    reply.begin.ravel(),
                    reply.end.ravel(),
                    strict=True,
                )
            ]
        ).reshape(len(self.rows), 8, 2)

    @cached_property
    def full(self):
        y = self.grade(self.orig)
        np.testing.assert_allclose(y, self.expected, rtol=0, atol=5e-8)
        return y

    def money(self, width):
        n = self.a["question"][:, None]
        return np.minimum(n + 3 + np.minimum(self.a["lengths"], width), 384).astype(int)

    def range(self, width):
        start = self.ptr[self.a["ids"]] + self.a["shifts"][:, :, WIDTHS.index(width)]
        size = self.money(width) - self.a["question"][:, None] - 3
        return self.slots[start, 0], self.slots[start + size - 1, 1]

    def classes(self, width):
        # The two policy-design sets have exactly one annotated answer.
        if self.bounds.shape != (len(self.rows), 1, 2):
            raise ValueError("Expected one annotation per question")
        left, right = self.range(width)
        start, end = self.bounds[:, 0, 0, None], self.bounds[:, 0, 1, None] - 1
        known = (start >= 0) & (end >= start)
        pos = np.stack([start, end], axis=-1)
        lo = pos < left[:, :, None]
        hi = pos >= right[:, :, None]
        z = np.where(lo, 1, np.where(hi, 2, 3))
        return np.where(self.hit[:, :, None], np.where(known[:, :, None], z, -1), 0)

    def dump(self, kind, width, depth, grades):
        path = HOME / f"target-{self.panel}-{kind}-{width}-{depth}.npy"
        np.save(path, grades)
        return digest(path)
