"""Reopen the sealed predictions in ranked order, without reading evidence labels."""

import csv
import json
from dataclasses import dataclass

import numpy as np

from src.data import CACHE, OUT, RESULTS
from src.edge_data import digest
from src.rooted_features import SIZE, examples, lexical, session
from src.vertex_data import text, titles
from src.vertex_study import verify

HOME = CACHE / "rooted"
MODELS = OUT / "rooted"


def tab(name):
    with (RESULTS / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def checks(*names):
    for name in names:
        verify("ROOTED-" + name + ".sha256")


def files(split):
    books = titles(split)
    source = "vertices_" + split + "_ask"
    verify("VERTICES-" + split.upper() + "_ASK.sha256", ("results/" + source + ".csv",))
    sheet = "subjects_inputs" if split == "train" else "role_" + split + "_records"
    verify(
        "SUBJECTS-INPUTS.sha256" if split == "train" else "ROLES-" + split.upper() + ".sha256",
        ("results/" + sheet + ".csv",),
    )
    result = {}
    for b, a, r in zip(books, tab(source), tab(sheet), strict=True):
        if b != int(a["book"]) or b != int(r["book"]):
            raise ValueError("Check book order")
        if split == "train":
            if int(r["fold"]) != b % 4:
                raise ValueError("Book fold changed")
            name = "subjects-input"
        else:
            if int(r["changed"]) or float(r["delta"]) > 1e-6:
                raise ValueError("Check proposal setup")
            name = "scores"
        result[b] = (a["source"], CACHE / "roles" / f"{name}-{b}.npz", r["sha256"])
    return result


@dataclass
class Source:
    book: int
    docs: list
    qs: list
    ids: np.ndarray
    scores: np.ndarray
    role: np.ndarray
    cost: np.ndarray
    original: np.ndarray | None

    def summary(self):
        return session(self.qs, self.scores, self.cost, self.role)

    def words(self):
        return lexical(self.docs, self.qs, self.ids)

    def sample(self, summary, word, rows, cols):
        return examples(
            summary, self.scores, self.cost, self.role, self.ids, len(self.docs), word, rows, cols
        )


def load(b, item):
    signature, path, h = item
    if digest(path) != h or digest(text(b)) != signature:
        raise ValueError("Changed source or previous reader")
    x = json.loads(text(b).read_bytes())
    docs = x["docs"]
    qs = x["questions"]
    with np.load(path, allow_pickle=False) as t:
        ids = t["ids"]
        s = t["faces_relative"]
        role = t["role_faces"]
        length = t["words"]
        orig = t["original_relative"] if b not in titles("train") else None
    if (
        ids.shape != (len(qs), SIZE)
        or s.shape != ids.shape
        or role.shape != (*s.shape, 4)
        or ids.dtype.kind not in "ui"
        or np.any((ids < 0) | (ids >= len(docs)))
        or np.any(np.diff(np.sort(ids, axis=1).astype(int), axis=1) <= 0)
        or not np.isfinite(s).all()
        or not np.isfinite(role).all()
        or not np.array_equal(length, np.array([len(p.split()) for p in docs])[ids])
        or (orig is not None and (orig.shape != s.shape or not np.isfinite(orig).all()))
    ):
        raise ValueError("Invalid book input")
    order = np.lexsort((ids, -s), axis=1)

    def take(z):
        return np.take_along_axis(z, order if z.ndim == 2 else order[:, :, None], axis=1)

    return Source(
        b,
        docs,
        qs,
        take(ids),
        take(s),
        take(role),
        take(length),
        None if orig is None else take(orig),
    )


def store(name, items):
    HOME.mkdir(exist_ok=True)
    file = HOME / (name + ".npz")
    other = file.with_suffix(".stage.npz")
    np.savez(other, **items)
    other.replace(file)
    return digest(file)


def read(name, signature):
    file = HOME / (name + ".npz")
    if digest(file) != signature:
        raise ValueError("Sealed local arrays changed")
    with np.load(file, allow_pickle=False) as t:
        return {k: t[k] for k in t.files}
