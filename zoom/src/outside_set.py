"""Reproducible, article-separated orders and optional training-only annotations."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .data import CACHE
from .outside_data import FIT, HOME, WIDTHS, Frame, Targets, Text, gold, pointer
from .outside_field import Memory

ROOT = CACHE / "aperture"


def source(name, side):
    return ROOT / f"{name}_{side}.npz"


def prepared(name, cpu=False):
    if name not in (*FIT, "tune", "check", "test", "adv"):
        raise ValueError("Check traffic name")
    if cpu and name != "fit":
        raise ValueError("Independent CPU audit is restricted to the first partition")
    return HOME / ("fit-cpu.npz" if cpu else f"{name}.npz")


def words(name, side):
    with np.load(source(name, side)) as f:
        return Text(f["ids"], f["ptr"])


def joined(seq):
    return Text(
        np.concatenate([t.token for t in seq]),
        pointer(np.concatenate([np.diff(t.ptr) for t in seq])),
    )


def selectors(name):
    if name in FIT:
        with np.load(source(name, "teacher")) as f:
            q, pairs = f["q"], f["doc"].reshape(-1, 2)
        rows = np.arange(len(pairs))
        if not np.array_equal(q, np.repeat(rows, 2)) or np.any(pairs[:, 0] == pairs[:, 1]):
            raise ValueError("Teacher alignment")
        return rows, pairs
    with np.load(CACHE / "checks" / f"{name}-input.npz") as f:
        return f["rows"], f["ids"]


def supervision(name, rows, pairs):
    if name not in FIT:
        raise ValueError("Gradient targets are restricted to fitting titles")
    with np.load(source(name, "labels")) as f:
        ids = f["labels"]
        bounds = f["bounds"]
    if not np.array_equal(pairs[:, 0], ids[rows]):
        raise ValueError("Wrong positive document")
    with np.load(source(name, "doc")) as f:
        labels = gold(ids[rows], bounds[rows], f["slots"], f["ptr"])
    z = np.full((2 * len(labels), 2), -1, "i")
    z[::2] = labels
    valid = np.ones(len(z), bool)
    valid[::2] = labels[:, 0] >= 0
    with np.load(source(name, "teacher")) as f:
        return np.diff(f["ptr"]), f["logit"], z, valid


@dataclass
class Study:
    frame: Frame
    bank: Memory
    starts: np.ndarray
    anchor: np.ndarray
    targets: Targets | None

    def pack(self, take, mode):
        return self.frame.pack(take, self.starts[take, mode], np.asarray(WIDTHS)[mode])

    @classmethod
    def load(cls, names=FIT, supervised=True, cpu=False):
        if not names or len(set(names)) != len(names):
            raise ValueError("Duplicate or empty archive")
        if supervised and not set(names).issubset(FIT):
            raise ValueError("Only fit articles may supply typed training targets")
        q, d, ii, jj, anchor = [], [], [], [], []
        starts, tokens, code, truth = [], [], [], []
        base_i = base_j = 0
        for name in names:
            rows, pairs = selectors(name)
            qu, doc = words(name, "query"), words(name, "doc")
            with np.load(prepared(name, cpu)) as f:
                if not np.array_equal(rows, f["rows"]) or not np.array_equal(pairs, f["pairs"]):
                    raise ValueError("Incompatible input order")
                a = f["starts"]
                raw, scale = f["code"], f["scale"]
                z = f["logits"]
                head = f["head"]
                if (
                    a.shape != (pairs.size, len(WIDTHS))
                    or raw.shape != (len(doc.token), 96)
                    or scale.shape != (len(doc.token), 1)
                    or z.shape != (doc.lengths(pairs).sum(), 3)
                    or head.shape != (*pairs.shape, 6)
                    or not np.isfinite(z).all()
                    or not np.isfinite(head).all()
                ):
                    raise ValueError("Invalid address forecasts")
                starts.append(a)
                code.append(mx.array(raw).astype(mx.float16) * mx.array(scale))
                tokens.append(mx.array(z))
                anchor.append(head.reshape(-1, 6))
                mx.eval(tokens[-1], code[-1])
            q.append(qu)
            d.append(doc)
            ii.append(base_i + np.repeat(rows, pairs.shape[1]))
            jj.append(base_j + pairs.ravel())
            base_i += len(qu.ptr) - 1
            base_j += len(doc.ptr) - 1
            if supervised:
                truth.append(supervision(name, rows, pairs))
        docs = joined(d)
        j = np.concatenate(jj)
        frame = Frame(joined(q), docs, np.concatenate(ii), j, pointer(docs.lengths(j)))
        mem = Memory(mx.concatenate(code), mx.concatenate(tokens))
        mx.eval(mem.code, mem.hint)
        targets = None
        if truth:
            count, logits, label, ok = (np.concatenate(part) for part in zip(*truth, strict=True))
            if not np.array_equal(count - 1, frame.dimensions(np.arange(len(j)), 384)[2]):
                raise ValueError("Teacher saw a different length")
            targets = Targets.build(pointer(count), logits, label, ok)
        return cls(frame, mem, np.concatenate(starts), np.concatenate(anchor), targets)
