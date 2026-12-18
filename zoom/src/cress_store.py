"""Separation between observations independent of the reply and a single bought measurement."""

import csv
from dataclasses import dataclass

import numpy as np

from .data import CACHE, RESULTS
from .guten import check
from .poppy_store import PER, SPLITS, graph, inventory
from .tulip import digest
from .velocity_store import check_seals

HOME = CACHE / "cress"
PAID = (
    "output",
    "capped",
    "blank",
    "answer",
    "unique_answer",
    "chars",
    "longest_word",
    "characters_per_word",
    "repeat",
    "repeat_rate",
    "numeral",
    "starts_cap",
    "answer_covered",
    "grounded",
    "support_density",
    "support_f1",
    "answer_in_question",
    "question_in_answer",
    "new_answer",
    "new_covered",
    "outside",
    "outside_rate",
    "exact_piece",
    "polarity",
    "cue_match",
    "first_word",
    "unseen_source",
)


def address(book, kind):
    return HOME / (str(book) + "-" + kind + ".npz")


def table(tag):
    with (RESULTS / ("cress_" + tag + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def open_book(ref, kind):
    f = address(ref["book"], kind)
    check(f.stat().st_size == int(ref["bytes"]) and digest(f) == ref["sha"])
    with np.load(f) as z:
        return dict(z)


def list_books(split):
    check_seals(
        "CRESS-SOURCE-PLAN",
        "CRESS-SOURCE-CODE",
        "CRESS-INPUT-CODE",
        "CRESS-STORE-CODE",
        "CRESS-" + split.upper() + "-SOURCE",
    )
    return zip(inventory(split), table(split + "_source"), strict=True)


@dataclass(frozen=True)
class Source:
    layout: object
    fields: tuple
    x: np.ndarray
    covariance: np.ndarray
    prompt: np.ndarray
    input: np.ndarray

    def offsets(self):
        return self.layout.ptr[::3]

    def rows(self):
        sizes = np.diff(self.offsets())
        start = step = 0
        for n in sizes:
            stop = start + n
            end = step + n * n
            pick = self.prompt[start:stop]
            ids, idx = np.unique(pick, return_inverse=True)
            cov = self.covariance[:, step:end].reshape(3, n, n)
            check(len(ids) > 0 and np.allclose(cov, cov.transpose(0, 2, 1)))
            yield slice(start, stop), cov, idx, ids, self.input[ids]
            start, step = stop, end
        check(step == self.covariance.shape[1] and start == len(self.x))


def before(row, ref):
    check(
        row["book"] == ref["book"] and row["sha"] == ref["layout"] and row["split"] == ref["split"]
    )
    layout, names, *_ = graph(row, False)
    z = open_book(ref, "source")
    check(tuple(z["policies"]) == names and np.array_equal(layout.sizes, z["sizes"]))
    check(tuple(z["kernels"]) == ("positions", "vocabulary", "interval"))
    data = Source(layout, tuple(z["fields"]), z["x"], z["cov"], z["prompts"], z["physical"])
    check(
        data.x.shape == (layout.ptr[-1], len(data.fields)) and data.x.dtype == np.dtype("float32")
    )
    check(
        len(data.input) == int(ref["physical"]) and np.array_equal(data.input[data.prompt], z["io"])
    )
    used = np.concatenate([ids for _, _, _, ids, _ in data.rows()])
    check(np.array_equal(np.sort(used), np.arange(len(data.input))))
    check(len(data.offsets()) == PER + 1)
    return data


def measures(split):
    check(split in SPLITS)
    check_seals("CRESS-POST-CODE", "CRESS-" + split.upper() + "-PAID")
    for (r, ref), p in zip(list_books(split), table(split + "_paid"), strict=True):
        check(p["book"] == r["book"] and p["source"] == ref["sha"])
        yield r, ref, p


def after(ref, b):
    v = open_book(ref, "paid")
    check(tuple(v["fields"]) == PAID)
    y = v["paid"]
    check(y.shape == (len(b.x), len(PAID)) and np.isfinite(y).all() and (y[:, 0] > 0).all())
    check(v["lengths"].shape == b.input.shape and np.array_equal(v["lengths"][b.prompt], y[:, 0]))
    return y
