"""Load one source at a time. Neither evidence nor answers are inputs to these methods."""

import csv
import json
from dataclasses import dataclass

import numpy as np

from .bearings import TIED, Addresses, boundaries, cosine, pool, rank, weights
from .data import CACHE
from .index import BM
from .rays_data import VOLUMES, archive, calibrate, source
from .tangent_data import BOOKS, HEADS, PREVIOUS, WIDTH, head

FOLDER = CACHE / "bearings"


def address_path(book, tag):
    if tag not in ("q", "k", "v", "hidden", "ids"):
        raise ValueError("Check feature name")
    if book in BOOKS:
        return PREVIOUS / "tmp" / f"{book}-{tag}.npy"
    if book in VOLUMES:
        return archive(book, tag) if tag in ("k", "v") else FOLDER / f"{book}-{tag}.npy"
    raise ValueError("Unknown book")


def ask_path(book):
    if book not in BOOKS + VOLUMES:
        raise ValueError("Unknown panel")
    return FOLDER / f"{book}-ask.npz"


def book_text(book):
    if book in BOOKS:
        with (PREVIOUS / "data" / "questions.tsv").open() as stream:
            queries = [
                r["question"] for r in csv.DictReader(stream, delimiter="\t") if r["book"] == book
            ]
        rows = json.loads((PREVIOUS / "tmp" / f"{book}-passages.json").read_bytes())
        return [r["text"] for r in rows], queries
    obj = json.loads(source(book).read_bytes())
    return obj["docs"], obj["questions"]


def source_ptr(book):
    if book in BOOKS:
        with np.load(PREVIOUS / "output" / f"{book}-exact.npz") as f:
            return f["offsets"].astype(np.int64)
    with np.load(archive(book, "means")) as f:
        return f["ptr"]


def read_doc(book, tag):
    src = np.load(address_path(book, tag), mmap_mode="r")
    if tag == "ids":
        if src.ndim != 1 or src.dtype != np.uint16:
            raise ValueError("Wrong codes")
    elif src.ndim != 2 or src.shape[1] != HEADS * WIDTH or src.dtype != np.float16:
        raise ValueError("Wrong whole source projection")
    return src


def input_values(ids):
    vocab = np.load(PREVIOUS / "tmp" / "vocab.npy", mmap_mode="r")
    return vocab[ids].astype(np.float16)


@dataclass
class Bank:
    book: int | str
    where: Addresses
    ask: dict

    @classmethod
    def load(cls, book):
        codes = read_doc(book, "ids")
        ptr = boundaries(source_ptr(book), len(codes))
        with np.load(ask_path(book)) as f:
            ask = dict(f)
        end = boundaries(ask["ptr"], len(ask["ids"]))
        a = Addresses(ptr, end, weights(codes, ptr, ask["ids"]))
        for key in ("q", "k", "v", "hidden"):
            if ask[key].shape != (end[-1], 384) or ask[key].dtype != np.float16:
                raise ValueError("Question panel differs")
        return cls(book, a, ask)

    def inputs(self, channel):
        if channel not in TIED:
            raise ValueError("Unknown tied geometry")
        if channel == "input":
            return input_values(read_doc(self.book, "ids")), input_values(self.ask["ids"])
        return read_doc(self.book, channel), self.ask[channel]

    def native(self, centered, tick=None):
        mat = read_doc(self.book, "k")
        name = "centered" if centered else "native"
        scores, orders = {}, {}
        for h in range(HEADS):
            k = head(mat, h)
            q = head(self.ask["q"], h)
            if centered:
                q -= calibrate(h, True, 1024).mean(axis=0, dtype=np.float64).astype(np.float32)
            x = self.where.compute(k, q)
            if not centered:
                for key in ("mass_t1_flat", "log_t1_flat"):
                    orders[f"head{h:02d}_{key}"] = rank(x[key])
            if not scores:
                scores = x
            else:
                for tag, v in x.items():
                    scores[tag] += v
                del v, x
            if tick is not None:
                tick(name, h)
        for tag, val in scores.items():
            orders[f"{name}_{tag}"] = rank(val / HEADS)
        return orders

    def tied(self, tag):
        k, q = self.inputs(tag)
        scores = self.where.compute(k, q, tied=True)
        return {f"{tag}_{key}": rank(x) for key, x in scores.items()}

    def controls(self):
        keys, q = self.inputs("hidden")
        dv = cosine(pool(keys, self.where.doc))
        qv = cosine(pool(q, self.where.ask))
        result = {"pooled": rank(qv @ dv.T)}
        docs, asks = book_text(self.book)
        if self.where.shape() != (len(asks), len(docs)):
            raise ValueError("Addresses do not match source text")
        result["bm25"] = rank(BM(docs).score(asks))
        if self.book in VOLUMES:
            base = source(self.book).parent
            with np.load(base / f"scores-{self.book}.npz") as f:
                for tag in ("bm", "tfidf", "dense", "late", "mixed"):
                    result["old_" + tag] = rank(f[tag])
            with np.load(base / f"pred-local-{self.book}.npz") as f:
                # The earlier shortlist has score ties. Apply the same position tie to these.
                order = np.lexsort((f["ids"], -f["score"]), axis=1)[:, :32]
                result["old_local"] = np.take_along_axis(f["ids"], order, axis=1)
        return result
