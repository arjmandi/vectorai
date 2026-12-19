"""Neural work at an individual reading site and the integrity checks for a reader."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE
from .guten import check
from .voice_encoder import digest

PUBLIC = ("mr2", "tiny", "mini", "tiny4", "mr6", "electra")
DEPTHS = (4, 6, 8)
STUDENTS = {f"{kind}{n}": (n, kind) for n in DEPTHS for kind in ("plain", "dynamics")}
BASE = "teacher"
METHODS = (BASE, *STUDENTS, *PUBLIC)


@dataclass(frozen=True)
class Shape:
    depth: int
    hidden: int
    inner: int
    heads: int
    project: int = 0

    @property
    def linear(self):
        d = self.hidden
        return self.depth * (4 * d * d + 2 * d * self.inner) + 2 * d + self.project * d

    @property
    def attention(self):
        return 2 * self.depth * self.hidden

    def work(self, tokens):
        x = np.asarray(tokens)
        check(x.dtype.kind in "iu" and (x >= 0).all() and (x <= 512).all())
        v = x.astype("i8")
        return (self.linear + self.attention * v) * v


SHAPES = {
    BASE: Shape(12, 384, 1536, 12),
    **{k: Shape(n, 384, 1536, 12) for k, (n, _) in STUDENTS.items()},
    "mr2": Shape(2, 128, 512, 2),
    "tiny": Shape(2, 128, 512, 2),
    "mini": Shape(4, 256, 1024, 4),
    "tiny4": Shape(4, 312, 1200, 12),
    "mr6": Shape(6, 384, 1536, 12),
    "electra": Shape(12, 256, 1024, 4, 128),
}


def suite(winners, names=METHODS):
    from .net import Net
    from .shortcut_device import student
    from .slim import Slim

    names = tuple(names)
    check(names and len(set(names)) == len(names) and set(names) <= set(METHODS))
    teach = Net("reader")
    source = CACHE / "reader" / "model.safetensors"
    h = digest(source)
    model = {}
    receipts = []
    vocab = (CACHE / "reader" / "vocab.txt").read_bytes().splitlines()
    for k in names:
        dims = SHAPES[k]
        if k == BASE:
            f = source
            net = teach
        elif k in STUDENTS:
            depth, kind = STUDENTS[k]
            (row,) = [r for r in winners if int(r["size"]) == depth and r["kind"] == kind]
            check(row["filename"] == f"shortcut_{depth}_{kind}.safetensors")
            f = CACHE / "shortcut" / row["filename"]
            check(digest(f) == row["sha256"] and f.stat().st_size == int(row["bytes"]))
            net = student(teach, f, depth)
        else:
            f = CACHE / "slim" / k / "converted.safetensors"
            check(f.with_name("vocab.txt").read_bytes().splitlines() == vocab)
            net = Slim(k)
        actual = Shape(
            net.layers,
            net.cfg["hidden_size"],
            net.cfg["intermediate_size"],
            net.h,
            net.cfg["embedding_size"] if k == "electra" else 0,
        )
        check(
            actual == dims
            and net.pad == 0
            and net.name == "reader"
            and net.cfg["max_position_embeddings"] >= 512
        )
        model[k] = net
        # The reader is used with half precision, even if its checkpoint is full precision.
        params = sum(w.size for w in net.w.values())
        receipts.append(
            dict(
                mode=k,
                **vars(dims),
                linear=dims.linear,
                attention=dims.attention,
                source=digest(f),
                bytes=f.stat().st_size,
                teacher=h,
                parameters=params,
                memory=2 * params,
            )
        )
    return model, receipts


class Count:
    """Collect actual padded shapes, without affecting batching or changing model outputs."""

    def __init__(self, model, shape):
        self.net = model
        self.t, self.pad, self.name = model.t, model.pad, model.name
        self.shape = shape
        self.shapes = []

    def predict(self, ids, types):
        self.shapes.append(ids.shape)
        return self.net.predict(ids, types)

    def usage(self, work, stats):
        check(
            sum(m * n for m, n in self.shapes) == stats["padded"]
            and len(self.shapes) == stats["batches"]
        )
        check(
            stats["split"] == 0
            and (work[:, :, 1] == 1).all()
            and work[:, :, 0].sum() == stats["tokens"]
        )
        check(
            sum(m for m, n in self.shapes) == stats["pairs"] == stats["calls"] == work[:, :, 0].size
        )
        unpadded = int(self.shape.work(work[:, :, 0]).sum())
        paid = int(sum(m * int(self.shape.work(n)) for m, n in self.shapes))
        check(paid >= unpadded > 0 and max(n for m, n in self.shapes) <= 512)
        return dict(macs=unpadded, issued=paid)
